"""wizard-voice-service#16: long voice notes silently lost 30-second slices.

The speech gate read clear, loud speech in two 30 s slices as "no speech"
(Silero's streamed pass with carried state peaked at 0.596; fresh 5 s windows
of the same audio read 0.968), dropped them, and the service answered 200 with
only the last slice's words and nothing saying audio was missing.

These tests run the real ffmpeg slicing, the real gate code and the real HTTP
route. Only Silero's per-frame output is replaced, by the owner's measured
behaviour, because synthetic speech does not make the real detector miss.
"""
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import jobs
import providers
import server
import speech_gate as gate
from config import ProviderConfig

CONFIG = ProviderConfig(
    name="tinfoil", model="voxtral-small-24b",
    endpoint="http://127.0.0.1:3301/v1/audio/transcriptions",
    api_key_env="TEST_KEY", attested=True, language="en", timeout=120,
)


def _fixture(path: Path, seconds: float, quiet: tuple[float, float] | None = None,
             steady: bool = False) -> Path:
    """Continuous loud sound near full scale (about -12 dBFS RMS). It rises and
    falls four times a second like syllables (wizard-voice-service#22: real
    speech stands out above the room); `steady` leaves it flat, like a fan."""
    af = "volume=0.5" if steady else "volume=0.5,tremolo=f=4:d=0.95"
    if quiet:
        af += f",volume=enable='between(t,{quiet[0]},{quiet[1]})':volume=0.0005"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         f"anoisesrc=color=pink:amplitude=0.9:duration={seconds}:sample_rate=48000",
         "-af", af, "-ac", "1", "-c:a", "libopus", str(path)],
        check=True,
    )
    return path


def _collapsed_detector(audio):
    """The owner's slices 1-2: one streamed pass over a long, loud slice never
    has two frames >= 0.35 (peak 0.596); a fresh 5 s read of it does."""
    frames = range(0, len(audio), 512)
    if len(audio) > 5 * 16000:
        for n, _ in enumerate(frames):
            yield 0.596 if n == 40 else 0.1
        return
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
    for _ in frames:
        yield 0.97 if rms >= 0.01 else 0.02


def _never_speech(audio):
    for _ in range(0, len(audio), 512):
        yield 0.05


@pytest.fixture
def service(monkeypatch):
    """Real slicing at 30 s (WIZARD_STT_PROVIDER_CHUNK_SECONDS=30, as in the
    report) with a provider that answers one word per half second of the exact
    audio it was sent, so seams reconcile like a real reading."""
    monkeypatch.setattr(providers, "WHOLE_NOTE_SECONDS", 30.0)
    monkeypatch.setattr(providers, "PROVIDER_CHUNK_SECONDS", 30)
    monkeypatch.setattr(providers, "load_provider_config", lambda: CONFIG)
    monkeypatch.setattr(providers, "load_api_key", lambda _: "k")
    spans: dict[str, tuple[float, float]] = {}
    real = providers.normalize_audio_chunks

    def normalize(source, directory, **kw):
        chunks = real(source, directory, chunk_seconds=30)
        spans.update({p.name: s for p, s in zip(chunks, chunks.spans)})
        return chunks

    monkeypatch.setattr(providers, "normalize_audio_chunks", normalize)
    sent: list[str] = []
    empty: set[str] = set()

    def provider(chunk, config, api_key, prompt=""):
        sent.append(chunk.name)
        if chunk.name in empty:
            raise providers.ProviderError("tinfoil returned no transcript")
        a, b = spans[chunk.name]
        return " ".join(f"w{k}" for k in range(int(a * 2), int(b * 2)))

    monkeypatch.setattr(providers, "_transcribe_chunk", provider)
    return {"spans": spans, "sent": sent, "empty": empty}


def _speech_heard_only_in_last_slice(monkeypatch, service):
    """The detector hears nothing in any view, except in the note's last slice
    (like the owner's 10.5 s tail)."""
    monkeypatch.setattr(gate, "speech_probabilities", _never_speech)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 1)
    real = gate.read_pcm
    calls = []

    def reading(pcm):
        calls.append(1)
        result = real(pcm)
        if len(calls) == len(service["spans"]):
            return gate.SpeechReading(False, rms=result.rms)
        return result

    monkeypatch.setattr(gate, "read_pcm", reading)


def _post(audio: Path):
    return TestClient(server.app).post(
        "/v1/audio/transcriptions", files={"file": (audio.name, audio.read_bytes(), "audio/webm")})


def test_fresh_windows_find_speech_a_long_streamed_pass_misses(monkeypatch):
    monkeypatch.setattr(gate, "speech_probabilities", _collapsed_detector)
    loud = (np.random.default_rng(16).uniform(-0.9, 0.9, 27 * 16000) * 32767).astype("<i2")
    assert not gate.has_possible_speech(loud.astype(np.float32) / 32768)  # the bug's reading
    assert gate.pcm_is_no_speech(loud.tobytes()) is False


def test_loud_67_second_note_comes_back_whole(monkeypatch, tmp_path, service):
    # Asked 1: no slice of clear, loud speech is dropped; every slice reaches the provider.
    monkeypatch.setattr(gate, "speech_probabilities", _collapsed_detector)
    response = _post(_fixture(tmp_path / "loud.webm", 67))
    assert response.status_code == 200, response.text
    body = response.json()
    assert sorted(service["sent"]) == sorted(service["spans"])  # all slices sent
    assert len(service["spans"]) >= 2
    words = body["text"].split()
    end = max(b for _, b in service["spans"].values())
    assert words[0] == "w0" and words[-1] == f"w{int(end * 2) - 1}"
    assert len(words) == int(end * 2)
    assert body["partial"] is False and body["dropped_seconds"] == 0


def test_loud_slice_the_detector_never_hears_still_reaches_the_provider(monkeypatch, tmp_path, service):
    # Even when every view of the detector says "no speech", loud audio in a
    # sliced note is decided by the provider, never by the detector alone.
    _speech_heard_only_in_last_slice(monkeypatch, service)
    body = _post(_fixture(tmp_path / "loud.webm", 67)).json()
    assert sorted(service["sent"]) == sorted(service["spans"])
    assert body["text"].split()[0] == "w0" and body["partial"] is False


def test_loud_steady_noise_slice_never_reaches_the_provider(monkeypatch, tmp_path, service):
    # wizard-voice-service#22 (belt and braces): a loud slice the detector
    # hears nothing in, with no frame standing out above the room (a fan, room
    # hum), is not sent: the model would fill it with invented words. It is
    # left out and reported, never delivered as the owner's words.
    _speech_heard_only_in_last_slice(monkeypatch, service)
    body = _post(_fixture(tmp_path / "fan.webm", 67, steady=True)).json()
    last = sorted(service["spans"], key=lambda name: service["spans"][name][0])[-1]
    assert service["sent"] == [last]
    assert body["partial"] is True and body["dropped_seconds"] > 0
    assert body["text"].split()[0] != "w0"


def test_long_loud_note_with_no_speech_anywhere_is_still_no_speech(monkeypatch, tmp_path, service):
    # Loud noise with no speech in any slice never reaches the provider, so it
    # can never come back as invented words.
    monkeypatch.setattr(gate, "speech_probabilities", _never_speech)
    response = _post(_fixture(tmp_path / "noise.webm", 67))
    assert response.status_code == 422
    assert service["sent"] == []


def test_empty_provider_reading_of_a_loud_silent_slice_is_silence(monkeypatch, tmp_path, service):
    monkeypatch.setattr(gate, "speech_probabilities", _collapsed_detector)
    audio = _fixture(tmp_path / "loud.webm", 67)
    # Detector: slice 2 holds no speech; provider agrees (empty reading).
    real = gate.read_pcm
    calls = []

    def reading(pcm):
        calls.append(1)
        return gate.SpeechReading(True, rms=0.2) if len(calls) == 2 else real(pcm)

    monkeypatch.setattr(gate, "read_pcm", reading)
    service["empty"].add("voice-whole-split1.mp3")
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 1)
    response = _post(audio)
    assert response.status_code == 200, response.text
    assert "voice-whole-split1.mp3" in service["sent"]
    assert response.json()["partial"] is False


def test_left_out_audio_is_marked_partial_never_a_clean_200(monkeypatch, tmp_path, service, capfd):
    # Asked 2: a quiet stretch the detector reads as silent in every view is the
    # only audio left out, and then the answer says so.
    _speech_heard_only_in_last_slice(monkeypatch, service)
    monkeypatch.setenv("WIZARD_VOICE_RETAIN_FAILED_AUDIO", "1")
    audio = _fixture(tmp_path / "pause.webm", 100, quiet=(22, 78))
    response = _post(audio)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(service["sent"]) < len(service["spans"])
    assert body["partial"] is True
    assert 5 <= body["dropped_seconds"] <= 44
    assert "wizard-stt partial dropped_seconds=" in capfd.readouterr().err
    assert list(server.FAILED_AUDIO_DIR.iterdir())  # kept so the note can be retried


def test_voice_job_records_partial(tmp_path):
    store = jobs.VoiceJobStore(tmp_path / "jobs")
    audio = tmp_path / "a.webm"
    audio.write_bytes(b"audio")
    job = store.accept(audio, source_app="test", device_id="d", idempotency_key="k1")
    worker = jobs.VoiceJobWorker(store, transcriber=lambda path, language: providers.TranscriptionResult(
        "w1 w2", "tinfoil-attested", "voxtral-small-24b", 1.0, partial=True, dropped_seconds=31.5))
    assert worker.process_one()
    record = store.get(job.job_id)
    assert record["state"] == "completed"
    assert record["partial"] is True and record["dropped_seconds"] == 31.5


def test_existing_job_database_gains_partial_columns(tmp_path):
    import sqlite3
    root = tmp_path / "jobs"
    store = jobs.VoiceJobStore(root)
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("ALTER TABLE voice_jobs DROP COLUMN partial")
        conn.execute("ALTER TABLE voice_jobs DROP COLUMN dropped_seconds")
    jobs.VoiceJobStore(root)  # an update opens the old database
    with sqlite3.connect(store.db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(voice_jobs)")}
    assert {"partial", "dropped_seconds"} <= columns


def test_cli_does_not_pass_a_partial_transcript_as_complete(monkeypatch, capsys, tmp_path):
    import client
    monkeypatch.setattr(client, "transcribe_file", lambda *a, **k: {
        "text": "w1", "partial": True, "dropped_seconds": 31.5})
    monkeypatch.setattr("sys.argv", ["client", "--input", str(tmp_path / "x.webm")])
    assert client.main() == 3
    assert "incomplete" in capsys.readouterr().err


@pytest.fixture(autouse=True)
def _fixtures_stand_in_for_speech(monkeypatch):
    # The synthetic audio here stands in for speech, but Silero hears none in
    # it, so the #40 word budget would drop every stand-in reading.
    monkeypatch.setattr(providers, 'detect_speech_seconds', lambda path: 60.0)
