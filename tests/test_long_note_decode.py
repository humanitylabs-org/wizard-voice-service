"""Long notes: decoded once to samples and cut from them, gate readings before
waiting cuts, invented-text checks read while the provider call is out
(wizard-voice-service#51)."""
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

import providers

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
CONFIG = providers.ProviderConfig(
    name="tinfoil", model="voxtral-small-24b",
    endpoint="http://127.0.0.1:3301/v1/audio/transcriptions",
    api_key_env="TINFOIL_API_KEY", attested=True, language="en", timeout=30,
)


def _take(path: Path, seconds: int) -> Path:
    """Tone bursts in room noise with a pause every 4 s, as phone AAC."""
    subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}:sample_rate=48000",
         "-f", "lavfi", "-i", f"anoisesrc=d={seconds}:c=pink:a=0.003:r=48000",
         "-filter_complex",
         "[0:a]volume='if(lt(mod(t,4),2.6),0.5,0)':eval=frame[s];[s][1:a]amix=inputs=2:normalize=0",
         "-ac", "1", "-c:a", "aac", "-b:a", "64k", str(path)],
        check=True,
    )
    return path


def _recording_runner(calls):
    def run(args, **kwargs):
        calls.append(args)
        return subprocess.run(args, **kwargs)
    return run


@needs_ffmpeg
def test_a_long_note_is_never_encoded_whole_and_its_slices_come_from_the_samples(monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "SLICE_LENGTH_SET", True)
    source = _take(tmp_path / "note.m4a", 150)
    out = tmp_path / "out"
    out.mkdir()
    calls = []
    parts = providers.normalize_audio_chunks(source, out, chunk_seconds=30, runner=_recording_runner(calls))
    # One normalization of the whole note, and it is the WAV decode, not MP3.
    assert len(calls) == 1 and "pcm_s16le" in calls[0] and "libmp3lame" not in calls[0]
    assert not (out / "voice-whole.mp3").exists()
    assert parts.audio == out / "voice-whole.wav"
    assert len(parts) == 5 and all(p.suffix == ".mp3" and p.stat().st_size > 0 for p in parts)
    # Slices are MP3 as before: the provider never gets the WAV.
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels",
                            "-of", "csv=p=0", str(parts[1])], capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == "mp3,16000,1"


@needs_ffmpeg
def test_the_samples_cut_at_the_same_pauses_as_the_mp3_copy(monkeypatch, tmp_path):
    source = _take(tmp_path / "note.m4a", 150)
    wav, mp3 = tmp_path / "w.wav", tmp_path / "w.mp3"
    providers.decode_audio(source, wav)
    providers.normalize_audio(source, mp3)
    spans, cuts = {}, {}
    for path in (wav, mp3):
        levels, pauses = providers._scan_audio(path)
        cuts[path.suffix] = pauses
        spans[path.suffix] = providers._segment_spans(
            providers._audio_duration(path), pauses, 30,
            quiet=lambda target, radius, levels=levels: providers._quiet_point(levels, target, radius))
    assert len(cuts[".wav"]) == len(cuts[".mp3"]) >= 30
    assert all(abs(a - b) <= 0.05 for a, b in zip(cuts[".wav"], cuts[".mp3"]))
    assert len(spans[".wav"]) == len(spans[".mp3"]) == 5
    # Same rules: each edge is the quietest moment within EDGE_SNAP_SECONDS of the same mark.
    for (a, b), (c, d) in zip(spans[".wav"], spans[".mp3"]):
        assert abs(a - c) <= 2 * providers.EDGE_SNAP_SECONDS and abs(b - d) <= 2 * providers.EDGE_SNAP_SECONDS


@needs_ffmpeg
def test_a_short_note_is_normalized_exactly_as_before(tmp_path):
    source = _take(tmp_path / "note.m4a", 20)
    out = tmp_path / "out"
    out.mkdir()
    calls = []
    parts = providers.normalize_audio_chunks(source, out, runner=_recording_runner(calls))
    assert parts == [out / "voice-whole.mp3"]
    assert len(calls) == 1 and "libmp3lame" in calls[0]
    assert not (out / "voice-whole.wav").exists()


@needs_ffmpeg
def test_a_length_the_container_does_not_tell_keeps_the_mp3_path(monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "SLICE_LENGTH_SET", True)
    monkeypatch.setattr(providers, "_source_seconds", lambda source: None)
    source = _take(tmp_path / "note.m4a", 150)
    out = tmp_path / "out"
    out.mkdir()
    parts = providers.normalize_audio_chunks(source, out, chunk_seconds=30)
    assert parts.audio == out / "voice-whole.mp3" and len(parts) == 5


@needs_ffmpeg
def test_a_container_that_says_long_for_a_short_note_still_reads_it_whole(monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "_source_seconds", lambda source: 600.0)
    source = _take(tmp_path / "note.m4a", 20)
    out = tmp_path / "out"
    out.mkdir()
    assert providers.normalize_audio_chunks(source, out) == [out / "voice-whole.mp3"]


def test_a_waiting_gate_reading_goes_before_waiting_cuts():
    slots = providers._Slots(1)
    order = []
    slots.__enter__()  # one cut is running
    cuts = [threading.Thread(target=lambda i=i: (slots.__enter__(), order.append(f"cut{i}"), slots.__exit__()))
            for i in range(3)]
    for thread in cuts:
        thread.start()
    time.sleep(0.05)

    def gate():
        with slots.first():
            order.append("gate")

    reader = threading.Thread(target=gate)
    reader.start()
    time.sleep(0.05)
    slots.__exit__()
    for thread in [*cuts, reader]:
        thread.join(5)
    assert order[0] == "gate" and sorted(order[1:]) == ["cut0", "cut1", "cut2"]


def test_the_invented_text_check_is_read_while_the_provider_call_is_out(monkeypatch, tmp_path):
    chunks = []
    for index in range(3):
        path = tmp_path / f"voice-{index:03d}.mp3"
        path.write_bytes(b"x")
        chunks.append(path)
    monkeypatch.setattr(providers, "normalize_audio_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 8)
    monkeypatch.setattr(providers, "detect_no_speech", lambda chunk: False)
    checked = {chunk: threading.Event() for chunk in chunks}

    def seconds(chunk):
        checked[chunk].set()
        return 60.0

    def provider(chunk, *a, **k):
        # On the old order the check only starts after this reply: never set.
        assert checked[chunk].wait(5), "speech seconds were not read during the provider call"
        i = int(chunk.stem[-3:])
        return " ".join(f"w{i}x{n}" for n in range(14)) + f" join{i} anchor{i} words{i}"

    monkeypatch.setattr(providers, "detect_speech_seconds", seconds)
    monkeypatch.setattr(providers, "_transcribe_chunk", provider)
    monkeypatch.setattr(providers, "_reconcile_segments", lambda ordered, *a, **k: " ".join(ordered))
    import voice_timing
    metrics = {"chunks": []}
    token = voice_timing.CURRENT.set(metrics)
    try:
        result = providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")
    finally:
        voice_timing.CURRENT.reset(token)
    assert not result.partial and len(result.text.split()) == 3 * 17
    assert 0 <= metrics["first_send_ms"] < 5000  # the timing line says when the first slice left


def test_an_invented_reading_is_still_left_out_with_the_early_check(monkeypatch, tmp_path):
    chunk = tmp_path / "voice-whole.mp3"
    chunk.write_bytes(b"x")
    monkeypatch.setattr(providers, "normalize_audio_chunks", lambda *a, **k: [chunk])
    monkeypatch.setattr(providers, "detect_no_speech", lambda chunk: False)
    monkeypatch.setattr(providers, "detect_speech_seconds", lambda path: 0.0)
    monkeypatch.setattr(providers, "_transcribe_chunk", lambda *a, **k: " ".join(f"w{n}" for n in range(40)))
    with pytest.raises(providers.NoSpeechError):
        providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")


@needs_ffmpeg
def test_a_decoded_note_s_length_is_read_from_its_header(tmp_path):
    source = _take(tmp_path / "note.m4a", 20)
    wav = tmp_path / "w.wav"
    providers.decode_audio(source, wav)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)],
                           capture_output=True, text=True, check=True)
    assert abs(providers._audio_duration(wav) - float(probe.stdout)) < 0.001


def test_batched_speech_windows_read_the_same_as_one_by_one():
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnxruntime")
    import speech_gate
    fixture = Path(__file__).parent / "fixtures" / "speech-sentence.opus"
    pcm = subprocess.run([FFMPEG or "ffmpeg", "-v", "error", "-i", str(fixture), "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    audio = np.concatenate([audio] * 3 + [audio[:12345]])  # a short last window too
    windows = [audio[s:s + speech_gate.WINDOW_SAMPLES] for s in range(0, len(audio), speech_gate.WINDOW_SAMPLES)]
    assert len(windows) >= 2
    serial = [list(speech_gate.speech_probabilities(window)) for window in windows]
    assert speech_gate.window_probabilities(windows) == serial
    expected = sum(sum(p >= speech_gate.SPEECH_SURE for p in probs) for probs in serial) * speech_gate.FRAME / 16000
    assert speech_gate.speech_seconds(audio) == expected > 0
