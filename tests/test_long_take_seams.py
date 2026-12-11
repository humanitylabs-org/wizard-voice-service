"""wizard-voice-service#34: long phone voice notes failed forever with a 502.

An 8-minute phone take in a room never fell below the -35 dB pause threshold,
so every slice edge landed mid-word, the two readings of each overlap differed,
and a note-wide cap of four rereads turned five such seams into a permanent
`transcript_seam_unresolved` 502 that the phone resent forever.

The HTTP tests run the real ffmpeg normalising and slicing of a 500 s take on
the real route. The provider is a stand-in that reads the exact audio span it
was sent: a word wholly inside the span comes back as itself, a word cut by the
span's edge comes back garbled, like a real reading of a word cut in half.
"""
import time
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

import providers
import server
from config import ProviderConfig

CONFIG = ProviderConfig(
    name="tinfoil", model="voxtral-small-24b",
    endpoint="http://127.0.0.1:3301/v1/audio/transcriptions",
    api_key_env="TEST_KEY", attested=True, language="en", timeout=180,
)
RATE = 16000
SECONDS = 500
# Word k sounds from 0.5k+0.3 to 0.5k+0.65 s; the fixed 30 s marks and their
# +-4 s edges (26, 34, 56, ...) all fall in the middle of a word.
WORD_START, WORD_END, PERIOD = 0.3, 0.65, 0.5
WORDS = int((SECONDS - WORD_END) / PERIOD) + 1


def _noisy_take(path: Path) -> Path:
    """A 500 s take: tone 'words' at -12 dBFS with 0.15 s gaps, over room
    noise at -30 dBFS that never drops below the -35 dB pause threshold."""
    rng = np.random.default_rng(34)
    t = np.arange(SECONDS * RATE) / RATE
    noise = rng.normal(0, 1, t.size)
    noise *= 10 ** (-30 / 20) / np.sqrt(np.mean(noise ** 2))
    phase = (t - WORD_START) % PERIOD
    on = (t >= WORD_START) & (phase < WORD_END - WORD_START)
    tone = np.where(on, 10 ** (-12 / 20) * np.sqrt(2) * np.sin(2 * np.pi * 300 * t), 0.0)
    pcm = np.clip((noise + tone) * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())
    return path


def _reading(start: float, end: float) -> str:
    words = []
    for k in range(WORDS):
        s, e = PERIOD * k + WORD_START, PERIOD * k + WORD_END
        if e <= start or s >= end:
            continue
        words.append(f"w{k}" if start <= s and e <= end else f"cut{k}")
    return " ".join(words)


@pytest.fixture
def take(monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "PROVIDER_CHUNK_SECONDS", 30)
    monkeypatch.setattr(providers, "load_provider_config", lambda: CONFIG)
    monkeypatch.setattr(providers, "load_api_key", lambda _: "k")
    monkeypatch.setattr(providers, "detect_no_speech", lambda path: False)  # tones are not speech
    real_normalize = providers.normalize_audio_chunks
    monkeypatch.setattr(providers, "normalize_audio_chunks",
                        lambda source, directory, **kw: real_normalize(source, directory, chunk_seconds=30))
    spans: dict[str, tuple[float, float]] = {}
    real_render = providers._render_span

    def render(audio, start, end, out):
        spans[out.name] = (start, end)
        real_render(audio, start, end, out)

    monkeypatch.setattr(providers, "_render_span", render)
    sent: list[str] = []

    def provider(chunk, config, api_key, prompt=""):
        sent.append(chunk.name)
        return _reading(*spans[chunk.name])

    monkeypatch.setattr(providers, "_transcribe_chunk", provider)
    return {"audio": _noisy_take(tmp_path / "take.wav"), "spans": spans, "sent": sent}


def _post(audio: Path):
    return TestClient(server.app).post(
        "/v1/audio/transcriptions", files={"file": (audio.name, audio.read_bytes(), "audio/wav")})


def test_noise_above_the_pause_threshold_still_cuts_between_words(take, tmp_path):
    whole = tmp_path / "whole.mp3"
    providers.normalize_audio(take["audio"], whole)
    assert providers._pause_centres(whole) == []  # the room never reads as a pause
    segments = providers._segment_audio(whole, target_seconds=30)
    assert len(segments) == 17
    edges = [a for a, _ in segments.spans[1:]] + [b for _, b in segments.spans[:-1]]
    for edge in edges:  # every slice starts and stops in a gap between words
        phase = (edge - WORD_START) % PERIOD
        assert phase > WORD_END - WORD_START - 0.02, edge


def test_500_second_noisy_take_transcribes_completely(take):
    response = _post(take["audio"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["partial"] is False and body["dropped_seconds"] == 0
    assert body["text"].split() == [f"w{k}" for k in range(WORDS)]
    assert not any("-join" in name or "-cut" in name for name in take["sent"])


def test_more_than_four_conflicting_seams_never_fail_the_note(monkeypatch, take, capfd):
    # Edges at the fixed marks, mid-word (the old slicing): all 16 seams conflict.
    monkeypatch.setattr(providers, "EDGE_SNAP_SECONDS", 0.0)
    response = _post(take["audio"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["partial"] is False
    assert body["text"].split() == [f"w{k}" for k in range(WORDS)]  # every word, once
    assert sum(name.count("-join") for name in take["sent"]) >= 5  # more than the old cap of 4
    assert "transcript_seam_unresolved" not in capfd.readouterr().err


def _word_spans(n, length=38, step=30):
    return [(max(0, i * step - 4), i * step + length - 4) for i in range(n)]


def test_every_conflicting_seam_gets_its_own_reread(monkeypatch, tmp_path):
    # Six slices, five conflicting seams, each fixed by one union reread.
    spans = _word_spans(6)
    chunks = providers.ContextSegments([tmp_path / f"s{i}" for i in range(6)], tmp_path / "whole", spans)
    rendered = {}
    monkeypatch.setattr(providers, "_render_span", lambda a, s, e, out: rendered.__setitem__(out.name, (s, e)))
    monkeypatch.setattr(providers, "_transcribe_chunk", lambda chunk, *a: _reading(*rendered[chunk.name]))
    first = [_reading(*span) for span in spans]
    assert all(_seam_fails(l, r) for l, r in zip(first, first[1:]))
    dropped = []
    text = providers._reconcile_segments(first, chunks, CONFIG, "k", "", float("inf"), dropped)
    assert dropped == [] and "w0" in text and f"w{int(spans[-1][1] / PERIOD) - 2}" in text
    assert len(rendered) >= 5


def _seam_fails(left, right):
    try:
        providers._join_overlap(left, right)
    except providers.ProviderError:
        return True
    return False


def test_no_time_left_keeps_text_read_and_reports_seconds_left_out(monkeypatch, tmp_path):
    chunks = providers.ContextSegments([tmp_path / n for n in "abc"], tmp_path / "whole",
                                       [(0, 34), (26, 64), (56, 90)])
    request = Mock()
    monkeypatch.setattr(providers, "_transcribe_chunk", request)
    monkeypatch.setattr(providers, "_render_span", Mock())
    dropped = []
    text = providers._reconcile_segments(
        ["first part words here", "conflicting middle words", "words here last part"],
        chunks, CONFIG, "k", "", time.monotonic() - 1, dropped)
    assert text == "first part words here words here last part"
    assert dropped == [22.0]  # 34 s .. 56 s was heard only by the left-out middle
    request.assert_not_called()


def test_no_time_left_is_a_partial_200_not_a_retryable_502(monkeypatch, take):
    monkeypatch.setattr(providers, "EDGE_SNAP_SECONDS", 0.0)
    real = providers._reconcile_segments
    monkeypatch.setattr(providers, "_reconcile_segments",
                        lambda *a, **kw: real(*a[:5], time.monotonic() - 1, *a[6:], **kw))
    response = _post(take["audio"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["partial"] is True and body["dropped_seconds"] > 0
    assert "w0" in body["text"].split()


@pytest.fixture(autouse=True)
def _fixtures_stand_in_for_speech(monkeypatch):
    # The synthetic audio here stands in for speech, but Silero hears none in
    # it, so the #40 word budget would drop every stand-in reading.
    monkeypatch.setattr(providers, 'detect_speech_seconds', lambda path: 60.0)
