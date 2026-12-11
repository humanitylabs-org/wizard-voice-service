"""wizard-voice-service#21: the owner box's live-only behaviour, on main.

Real ffmpeg slicing, the real gate code, the real hedge and the real HTTP
route. Only the provider request is replaced: it answers one word per half
second of the exact audio it was sent (so seams reconcile like a real
reading) and can be told to stall or fail a slice, like Tinfoil's 502s.
"""
import json
import threading
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

import config
import providers
import server
import speech_gate as gate
from tests.test_long_note_slices import CONFIG, _fixture

BOX = dict(SLICE_LENGTH_SET=True, PROVIDER_CHUNK_SECONDS=30, CHUNK_CONCURRENCY=1)


def _speech(audio):
    for _ in range(0, len(audio), 512):
        yield 0.97


@pytest.fixture
def note(monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "load_provider_config", lambda: CONFIG)
    monkeypatch.setattr(providers, "load_api_key", lambda _: "k")
    monkeypatch.setattr(gate, "speech_probabilities", _speech)
    monkeypatch.delenv("WIZARD_VOICE_PRIVATE_BUFFER_DIR", raising=False)
    state = {"spans": {}, "calls": [], "fail": set(), "slow_first": set(), "lock": threading.Lock()}
    real = providers.normalize_audio_chunks

    def normalize(source, directory, **kw):
        chunks = real(source, directory, chunk_seconds=providers.PROVIDER_CHUNK_SECONDS)
        if hasattr(chunks, "spans"):
            state["spans"].update({p.name: s for p, s in zip(chunks, chunks.spans)})
        else:
            state["spans"][chunks[0].name] = (0.0, providers._audio_duration(chunks[0]))
        state["chunks"] = [p.name for p in chunks]
        return chunks

    monkeypatch.setattr(providers, "normalize_audio_chunks", normalize)

    def request(chunk, config, api_key, prompt=""):
        with state["lock"]:
            state["calls"].append(chunk.name)
            attempt = state["calls"].count(chunk.name)
        if chunk.name in state["fail"]:
            time.sleep(0.3)
            raise providers.ProviderError("tinfoil returned HTTP 502: upstream 502 Bad Gateway")
        if chunk.name in state["slow_first"] and attempt == 1:
            time.sleep(1.0)
        a, b = state["spans"][chunk.name]
        return " ".join(f"w{k}" for k in range(int(a * 2), int(b * 2)))

    monkeypatch.setattr(providers, "_request_text_once", request)
    state["audio"] = _fixture(tmp_path / "note.webm", 67)
    return state


def _post(note, mode=None):
    audio = note["audio"]
    data = {"mode": mode} if mode else {}
    return TestClient(server.app).post(
        "/v1/audio/transcriptions", data=data, files={"file": (audio.name, audio.read_bytes(), "audio/webm")})


def _box(monkeypatch, hedge=0.1):
    for name, value in BOX.items():
        monkeypatch.setattr(providers, name, value)
    monkeypatch.setattr(providers, "HEDGE_DELAY_SECONDS", hedge)


def _timing(capfd):
    lines = [line for line in capfd.readouterr().err.splitlines() if line.startswith("wizard_voice_timing ")]
    assert len(lines) == 1, lines
    return json.loads(lines[0].split(" ", 1)[1])


def test_box_settings_slice_a_67s_note_in_three_and_send_every_slice(note, monkeypatch, capfd):
    _box(monkeypatch)
    response = _post(note)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(note["chunks"]) == 3
    assert sorted(set(note["calls"])) == sorted(note["chunks"])  # every slice went to the provider
    words = body["text"].split()
    end = max(b for _, b in note["spans"].values())
    assert words[0] == "w0" and len(words) == int(end * 2) and body["partial"] is False
    row = _timing(capfd)
    assert row["status"] == "ok" and row["chunk_count"] == 3 and 66 < row["audio_seconds"] < 68
    assert [c["chunk"] for c in row["chunks"]] == [1, 2, 3]
    assert "w0" not in json.dumps(row)


def test_slice_3_failing_on_both_attempts_is_never_a_clean_200(note, monkeypatch, capfd):
    _box(monkeypatch)
    response = _post(note)  # learn the slice names
    third = note["chunks"][2]
    note["fail"].add(third)
    note["calls"].clear()
    capfd.readouterr()
    response = _post(note)
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail.startswith("tinfoil chunk 3/3 failed: tinfoil returned HTTP 502")
    assert "retry on whisper-large-v3-turbo failed: tinfoil returned HTTP 502" in detail
    # hedged: both attempts went to the provider on voxtral, then both again on
    # the whisper-large-v3-turbo retry (wizard-voice-service#17), which also fails.
    assert note["calls"].count(third) == 4
    row = _timing(capfd)
    assert row["status"] == "error" and row["chunks"][-1] == dict(row["chunks"][-1], hedge_fired=True, ok=False)


def test_slow_slice_is_won_by_the_hedge_on_the_same_route(note, monkeypatch, capfd):
    _box(monkeypatch)
    _post(note)
    second = note["chunks"][1]
    note["slow_first"].add(second)
    note["calls"].clear()
    capfd.readouterr()
    started = time.monotonic()
    response = _post(note)
    assert response.status_code == 200 and response.json()["partial"] is False
    assert note["calls"].count(second) == 2
    row = _timing(capfd)
    hedged = next(c for c in row["chunks"] if c["chunk"] == 2)
    assert hedged["hedge_fired"] and hedged["hedge_won"] and hedged["attempts"] == 2
    assert time.monotonic() - started < 5


def test_defaults_unchanged_whole_note_no_hedge_no_buffer(note, monkeypatch, tmp_path, capfd):
    monkeypatch.setattr(providers, "SLICE_LENGTH_SET", False)
    monkeypatch.setattr(providers, "HEDGE_DELAY_SECONDS", 0.0)
    response = _post(note)
    assert response.status_code == 200
    assert note["chunks"] == ["voice-whole.mp3"] and note["calls"] == ["voice-whole.mp3"]
    row = _timing(capfd)
    assert row["chunks"][0]["hedge_fired"] is False and row["chunks"][0]["attempts"] == 1


def _module_values(env):
    """Read the knobs in a fresh interpreter: reloading providers here would
    swap its classes under the other test modules."""
    import os
    import subprocess
    import sys
    clean = {k: v for k, v in os.environ.items()
             if k not in ("WIZARD_STT_HEDGE_DELAY_SECONDS", "WIZARD_STT_PROVIDER_CHUNK_SECONDS")}
    out = subprocess.run(
        [sys.executable, "-c", "import json, providers as p; print(json.dumps("
         "[p.HEDGE_DELAY_SECONDS, p.SLICE_LENGTH_SET, p.PROVIDER_CHUNK_SECONDS]))"],
        env=dict(clean, **env), capture_output=True, text=True, check=True,
        cwd=str(Path(__file__).resolve().parent.parent))
    return json.loads(out.stdout)


def test_module_defaults_without_env():
    assert _module_values({}) == [0.0, False, 720]
    assert _module_values({"WIZARD_STT_HEDGE_DELAY_SECONDS": "6",
                           "WIZARD_STT_PROVIDER_CHUNK_SECONDS": "30"}) == [6.0, True, 30]


@pytest.mark.parametrize("mode,kept", [(None, True), ("verbatim", True), ("meeting", False)])
def test_private_buffer_writes_audio_then_sidecar(note, monkeypatch, tmp_path, mode, kept):
    folder = tmp_path / "buffer"
    monkeypatch.setenv("WIZARD_VOICE_PRIVATE_BUFFER_DIR", str(folder))
    plain = _post(note, mode)
    assert plain.status_code == 200
    files = sorted(p.name for p in folder.iterdir()) if folder.exists() else []
    if not kept:
        assert files == []
        return
    sidecar = next(folder.glob("*.json"))
    meta = json.loads(sidecar.read_text())
    assert meta["text"] == plain.json()["text"] and meta["mode"] == (mode or "dictation")
    audio = folder / meta["audio"]
    assert audio.read_bytes() == note["audio"].read_bytes()
    assert oct(audio.stat().st_mode & 0o777) == "0o600" and oct(folder.stat().st_mode & 0o777) == "0o700"
    assert not list(folder.glob(".*.part"))


def test_private_buffer_failure_never_changes_the_response(note, monkeypatch, tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("WIZARD_VOICE_PRIVATE_BUFFER_DIR", str(blocker / "buffer"))
    response = _post(note)
    assert response.status_code == 200 and response.json()["text"].startswith("w0")


def test_private_buffer_off_by_default(note, tmp_path):
    before = set(Path(tmp_path).rglob("*"))
    assert _post(note).status_code == 200
    assert {p for p in Path(tmp_path).rglob("*") if p.suffix == ".json"} == {p for p in before if p.suffix == ".json"}


@pytest.mark.parametrize("model", ["voxtral-small-24b", "whisper-large-v3-turbo"])
def test_tinfoil_allows_both_models(tmp_path, model):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"stt": {"provider": "tinfoil", "providers": {"tinfoil": {"model": model}}}}))
    assert config.load_provider_config(path).model == model


def test_tinfoil_still_rejects_other_models(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"stt": {"provider": "tinfoil", "providers": {"tinfoil": {"model": "gpt-4o"}}}}))
    with pytest.raises(config.ProviderConfigurationError, match="voxtral-small-24b or whisper-large-v3-turbo"):
        config.load_provider_config(path)


@pytest.fixture(autouse=True)
def _fixtures_stand_in_for_speech(monkeypatch):
    # The synthetic audio here stands in for speech, but Silero hears none in
    # it, so the #40 word budget would drop every stand-in reading.
    monkeypatch.setattr(providers, 'detect_speech_seconds', lambda path: 60.0)
