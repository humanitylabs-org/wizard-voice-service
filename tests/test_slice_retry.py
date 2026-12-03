"""wizard-voice-service#17: retry a failed slice of a long voice note once on
whisper-large-v3-turbo before failing the note (switch tinfoil-slice-retry).

Real ffmpeg slicing, the real gate code and the real HTTP route. Only the
provider call is replaced: it answers one word per half second of the exact
audio it was sent (so seams reconcile like a real reading) and can be told to
fail a slice upstream, like Tinfoil's two 502s in wizard-voice-service#16.
"""
import json

import pytest
from fastapi.testclient import TestClient

import providers
import server
import speech_gate as gate
import wizard_switches
from config import ProviderConfig
from tests.test_long_note_slices import CONFIG, _collapsed_detector, _fixture


@pytest.fixture
def note(monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "WHOLE_NOTE_SECONDS", 30.0)
    monkeypatch.setattr(providers, "PROVIDER_CHUNK_SECONDS", 30)
    monkeypatch.setattr(providers, "CHUNK_CONCURRENCY", 1)
    monkeypatch.setattr(providers, "load_api_key", lambda _: "k")
    monkeypatch.setattr(gate, "speech_probabilities", _collapsed_detector)
    monkeypatch.setitem(wizard_switches._dir, "path", str(tmp_path / "switches"))
    state = {"config": CONFIG, "spans": {}, "calls": [], "fail": {}}
    monkeypatch.setattr(providers, "load_provider_config", lambda: state["config"])
    real = providers.normalize_audio_chunks

    def normalize(source, directory, **kw):
        chunks = real(source, directory, chunk_seconds=30)
        if hasattr(chunks, "spans"):
            state["spans"].update({p.name: s for p, s in zip(chunks, chunks.spans)})
        else:
            state["spans"][chunks[0].name] = (0.0, providers._audio_duration(chunks[0]))
        return chunks

    monkeypatch.setattr(providers, "normalize_audio_chunks", normalize)

    def provider(chunk, config, api_key, prompt=""):
        state["calls"].append((chunk.name, config.model))
        error = state["fail"].get((chunk.name, config.model))
        if error:
            raise providers.ProviderError(error)
        a, b = state["spans"][chunk.name]
        return " ".join(f"w{k}" for k in range(int(a * 2), int(b * 2)))

    monkeypatch.setattr(providers, "_transcribe_chunk", provider)
    state["audio"] = _fixture(tmp_path / "note.webm", 67)
    return state


def _switch(on: bool):
    wizard_switches._set("tinfoil-slice-retry", on)


def _post(note):
    audio = note["audio"]
    return TestClient(server.app).post(
        "/v1/audio/transcriptions", files={"file": (audio.name, audio.read_bytes(), "audio/webm")})


BAD_GATEWAY = "tinfoil returned HTTP 502: upstream 502 Bad Gateway"
SLICE = "voice-whole-split1.mp3"


def _full(note, body):
    words = body["text"].split()
    end = max(b for _, b in note["spans"].values())
    return words[0] == "w0" and words[-1] == f"w{int(end * 2) - 1}" and len(words) == int(end * 2)


def test_switch_is_declared_off_and_linked_to_the_issue():
    entry = next(x for x in wizard_switches.SWITCHES if x["id"] == "tinfoil-slice-retry")
    assert entry["default"] is False
    assert entry["issues"] == ["humanitylabs-org/wizard-voice-service#17"]


def test_switch_off_a_failed_slice_still_fails_the_note_unchanged(note):
    note["fail"][(SLICE, "voxtral-small-24b")] = BAD_GATEWAY
    response = _post(note)
    assert response.status_code == 502
    assert response.json()["detail"].startswith("tinfoil chunk 2/3 failed: tinfoil returned HTTP 502")
    assert all(model == "voxtral-small-24b" for _, model in note["calls"])


def test_switch_on_failed_slice_is_read_once_on_whisper_and_the_note_comes_back_whole(note, capfd):
    _switch(True)
    note["fail"][(SLICE, "voxtral-small-24b")] = BAD_GATEWAY
    response = _post(note)
    assert response.status_code == 200, response.text
    body = response.json()
    assert _full(note, body)
    assert body["retried_slices"] == ["2/3"] and body["retry_model"] == "whisper-large-v3-turbo"
    assert body["model"] == "voxtral-small-24b" and body["partial"] is False
    assert note["calls"].count((SLICE, "whisper-large-v3-turbo")) == 1
    assert [m for _, m in note["calls"]].count("whisper-large-v3-turbo") == 1  # only the failed slice
    assert "wizard-stt slice-retry slice=2/3 model=whisper-large-v3-turbo" in capfd.readouterr().err


def test_switch_on_whisper_also_failing_fails_the_note_naming_both(note):
    _switch(True)
    note["fail"][(SLICE, "voxtral-small-24b")] = BAD_GATEWAY
    note["fail"][(SLICE, "whisper-large-v3-turbo")] = "tinfoil returned HTTP 503"
    response = _post(note)
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "chunk 2/3 failed" in detail and "retry on whisper-large-v3-turbo failed: tinfoil returned HTTP 503" in detail
    assert note["calls"].count((SLICE, "whisper-large-v3-turbo")) == 1  # once, never more


@pytest.mark.parametrize("error", ["tinfoil route unavailable (RemoteDisconnected)", "tinfoil returned HTTP 429"])
def test_switch_on_unreachable_or_busy_upstream_is_retried(note, error):
    _switch(True)
    note["fail"][(SLICE, "voxtral-small-24b")] = error
    assert _post(note).status_code == 200


@pytest.mark.parametrize("error", ["tinfoil returned assistant_refusal", "tinfoil returned HTTP 400: bad audio",
                                   "transcript_seam_unresolved: retry with original audio"])
def test_switch_on_answers_that_are_not_upstream_failures_are_not_retried(note, error):
    _switch(True)
    note["fail"][(SLICE, "voxtral-small-24b")] = error
    assert _post(note).status_code == 502
    assert all(model == "voxtral-small-24b" for _, model in note["calls"])


def test_switch_on_other_providers_never_retry(note):
    _switch(True)
    note["config"] = ProviderConfig(
        name="openai-compatible", model="Systran/faster-whisper-small",
        endpoint="http://transcriber:8000/v1/audio/transcriptions", api_key_env="", attested=False,
        privacy="local-box")
    note["fail"][(SLICE, "Systran/faster-whisper-small")] = "openai-compatible returned HTTP 502"
    assert _post(note).status_code == 502
    assert {m for _, m in note["calls"]} == {"Systran/faster-whisper-small"}


def test_switch_on_a_short_note_sent_whole_is_retried_too(note, tmp_path):
    _switch(True)
    note["audio"] = _fixture(tmp_path / "short.webm", 20)
    note["fail"][("voice-whole.mp3", "voxtral-small-24b")] = BAD_GATEWAY
    response = _post(note)
    assert response.status_code == 200, response.text
    assert response.json()["retried_slices"] == ["1/1"]


def test_switch_on_without_failures_nothing_changes(note):
    _switch(True)
    body = _post(note).json()
    assert _full(note, body) and "retried_slices" not in body and "retry_model" not in body
    assert all(model == "voxtral-small-24b" for _, model in note["calls"])


def test_switch_file_state_is_read_per_request(note):
    _switch(True)
    _switch(False)
    data = json.loads((wizard_switches._file()).read_text())
    assert data == {"tinfoil-slice-retry": False}
    note["fail"][(SLICE, "voxtral-small-24b")] = BAD_GATEWAY
    assert _post(note).status_code == 502
