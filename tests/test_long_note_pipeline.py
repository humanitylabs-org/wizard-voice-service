"""Long notes: one decode for the cut scans, slices reach the provider as they
are ready, eight provider calls at a time (wizard-voice-service#48)."""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import providers

CONFIG = providers.ProviderConfig(
    name="tinfoil", model="voxtral-small-24b",
    endpoint="http://127.0.0.1:3301/v1/audio/transcriptions",
    api_key_env="TINFOIL_API_KEY", attested=True, language="en", timeout=30,
)
ROOT = Path(__file__).resolve().parents[1]
FFMPEG = shutil.which("ffmpeg")


def _chunks(tmp_path: Path, count: int) -> list[Path]:
    paths = []
    for index in range(count):
        path = tmp_path / f"voice-{index:03d}.mp3"
        path.write_bytes(b"x")
        paths.append(path)
    return paths


def _text(chunk: Path) -> str:
    i = int(chunk.stem[-3:])
    return f"part{i} shared context part{i+1} shared context"


def test_default_chunk_concurrency_is_eight():
    env = {k: v for k, v in os.environ.items() if k != "WIZARD_STT_CHUNK_CONCURRENCY"}
    out = subprocess.run([sys.executable, "-c", "import providers; print(providers.CHUNK_CONCURRENCY)"],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "8"
    env["WIZARD_STT_CHUNK_CONCURRENCY"] = "4"
    out = subprocess.run([sys.executable, "-c", "import providers; print(providers.CHUNK_CONCURRENCY)"],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "4"


def test_first_slice_is_sent_before_the_last_slice_is_read(monkeypatch, tmp_path):
    """The provider gets slice 1 while the gate is still reading slice 6."""
    chunks = _chunks(tmp_path, 6)
    monkeypatch.setattr(providers, "normalize_audio_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 8)
    monkeypatch.setattr(providers, "CUT_WORKERS", 2)
    monkeypatch.setattr(providers, "_CUT_SLOTS", threading.BoundedSemaphore(2))
    first_sent = threading.Event()

    def gate(chunk):
        if chunk == chunks[-1]:
            # On the old order (every reading before any call) this never fires.
            assert first_sent.wait(5), "slice 1 was not sent while slice 6 was being read"
        return False

    def fake(chunk, config, api_key, prompt=""):
        if chunk == chunks[0]:
            first_sent.set()
        return _text(chunk)

    monkeypatch.setattr(providers, "detect_no_speech", gate)
    monkeypatch.setattr(providers, "_transcribe_chunk", fake)
    result = providers.transcribe(Path("in.wav"), CONFIG, api_key="k")
    assert result.text == " ".join(f"part{i} shared context" for i in range(7))


def test_a_note_with_no_speech_anywhere_makes_no_provider_call(monkeypatch, tmp_path):
    chunks = _chunks(tmp_path, 5)
    monkeypatch.setattr(providers, "normalize_audio_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 8)
    # Loud and voiced, yet read as no speech: alone it would go to the provider.
    reading = providers.SpeechReading(True, rms=0.2, voiced=True)
    monkeypatch.setattr(providers, "detect_no_speech", lambda chunk: reading)
    calls = []
    monkeypatch.setattr(providers, "_transcribe_chunk", lambda *a, **k: calls.append(a) or "words")
    with pytest.raises(providers.NoSpeechError):
        providers.transcribe(Path("in.wav"), CONFIG, api_key="k")
    assert calls == []


def test_a_silent_slice_still_waits_for_the_others_then_is_read(monkeypatch, tmp_path):
    chunks = _chunks(tmp_path, 4)
    monkeypatch.setattr(providers, "normalize_audio_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 8)
    loud = providers.SpeechReading(True, rms=0.2, voiced=True)
    monkeypatch.setattr(providers, "detect_no_speech",
                        lambda chunk: loud if chunk == chunks[0] else False)
    monkeypatch.setattr(providers, "_transcribe_chunk", lambda chunk, *a, **k: _text(chunk))
    result = providers.transcribe(Path("in.wav"), CONFIG, api_key="k")
    assert result.text == " ".join(f"part{i} shared context" for i in range(5))


def test_first_failing_gate_by_position_fails_the_note(monkeypatch, tmp_path):
    chunks = _chunks(tmp_path, 5)
    monkeypatch.setattr(providers, "normalize_audio_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 8)

    def gate(chunk):
        index = int(chunk.stem[-3:])
        if index in {1, 3}:
            time.sleep(0.05 if index == 1 else 0)
            raise providers.SpeechGateError(f"gate {index} broke")
        return False

    monkeypatch.setattr(providers, "detect_no_speech", gate)
    monkeypatch.setattr(providers, "_transcribe_chunk", lambda chunk, *a, **k: _text(chunk))
    with pytest.raises(providers.ProviderError, match=r"chunk 2/5 failed: gate 1 broke"):
        providers.transcribe(Path("in.wav"), CONFIG, api_key="k")


def _cut_stubs(monkeypatch, render):
    monkeypatch.setattr(providers, "_audio_duration", lambda path: 300.0)
    monkeypatch.setattr(providers, "_scan_audio", lambda path: (None, []))
    monkeypatch.setattr(providers, "_quiet_point", lambda levels, target, radius: target)
    monkeypatch.setattr(providers, "_render_span", render)
    monkeypatch.setattr(providers, "CUT_WORKERS", 2)


def test_background_cuts_keep_spans_order_and_wait_per_slice(monkeypatch, tmp_path):
    release = threading.Event()
    rendered = {}

    def render(audio, start, end, out):
        if start > 0:
            release.wait(5)
        rendered[out.name] = (start, end)

    _cut_stubs(monkeypatch, render)
    whole = tmp_path / "voice-whole.mp3"
    parts = providers._segment_audio(whole, target_seconds=30, background=True)
    reference = providers._segment_spans(300.0, [], 30, quiet=lambda target, radius: target)
    assert parts.spans == reference
    assert [p.name for p in parts] == [f"voice-whole-split{i}.mp3" for i in range(len(parts))]
    parts.ready(0)  # slice 1 is usable while the others still wait
    assert "voice-whole-split0.mp3" in rendered and len(rendered) == 1
    release.set()
    parts.ready(len(parts) - 1)
    parts.settle()
    assert [rendered[p.name] for p in parts] == parts.spans


def test_background_cut_failure_fails_the_note_with_the_same_error(monkeypatch, tmp_path):
    def render(audio, start, end, out):
        if start > 100:
            raise providers.ProviderError("context segment could not be prepared")
        out.write_bytes(b"x")

    _cut_stubs(monkeypatch, render)
    monkeypatch.setattr(providers, "normalize_audio", lambda source, output, **k: output.write_bytes(b"x"))
    monkeypatch.setattr(providers, "SLICE_LENGTH_SET", True)
    monkeypatch.setattr(providers, "PROVIDER_CHUNK_SECONDS", 30)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 8)
    monkeypatch.setattr(providers, "detect_no_speech", lambda chunk: False)
    monkeypatch.setattr(providers, "_transcribe_chunk", lambda *a, **k: "words here")
    with pytest.raises(providers.ProviderError, match="could not be prepared"):
        providers.transcribe(tmp_path / "in.m4a", CONFIG, api_key="k")


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
def test_one_decode_scan_matches_the_two_separate_scans(tmp_path):
    np = pytest.importorskip("numpy")
    audio = tmp_path / "take.mp3"
    # 40 s of tone bursts in room noise with real pauses between them.
    subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=220:duration=40:sample_rate=16000",
         "-f", "lavfi", "-i", "anoisesrc=d=40:c=pink:a=0.003:r=16000",
         "-filter_complex",
         "[0:a]volume='if(lt(mod(t,4),2.6),0.5,0)':eval=frame[s];[s][1:a]amix=inputs=2:normalize=0",
         "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "64k", str(audio)],
        check=True,
    )
    levels, pauses = providers._scan_audio(audio)
    assert pauses == providers._pause_centres(audio)
    assert len(pauses) >= 5
    reference = providers._quiet_levels(audio)
    assert levels is not None and reference is not None
    assert np.array_equal(levels, reference)


def test_one_decode_scan_failure_is_the_pause_detection_error(tmp_path):
    with pytest.raises(providers.ProviderError, match="audio pause detection failed"):
        providers._scan_audio(tmp_path / "missing.mp3")
