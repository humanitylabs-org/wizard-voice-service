"""Deterministic synthetic providers only; no live audio or provider calls."""
import io
import json
import threading
import time
from dataclasses import replace

import pytest
from fastapi import HTTPException, UploadFile

import providers as p
import server
import voice_timing

CONFIG = p.ProviderConfig(name="tinfoil", model="voxtral-small-24b",
    endpoint="http://127.0.0.1:3301/v1/audio/transcriptions", api_key_env="TEST", attested=True,
    timeout=1)


@pytest.fixture
def hedge(monkeypatch):
    monkeypatch.setattr(p, "HEDGE_DELAY_SECONDS", .02)
    metrics = {"chunks": []}
    token = voice_timing.CURRENT.set(metrics)
    yield metrics
    voice_timing.CURRENT.reset(token)


def test_slow_first_hedge_wins_without_joining_loser(monkeypatch, tmp_path, hedge):
    release = threading.Event()
    ended = threading.Event()
    lock = threading.Lock()
    calls = []
    def fake(audio, config, key, prompt):
        with lock:
            calls.append(config)
            number = len(calls)
        if number == 1:
            release.wait(2)
            ended.set()
        return f"reading {number}"
    monkeypatch.setattr(p, "_transcribe_chunk", fake)
    try:
        assert p._hedged_transcribe_chunk(tmp_path / "fake", CONFIG, "key") == "reading 2"
        assert not ended.is_set()  # response never waits for the losing HTTP call
        assert len(calls) == 2
        assert calls[0].endpoint == calls[1].endpoint == CONFIG.endpoint
        assert calls[0].model == calls[1].model == CONFIG.model
        assert 0 < calls[1].timeout < CONFIG.timeout  # same deadline, not +hedge delay
        assert hedge["chunks"][0]["hedge_won"] is True
    finally:
        release.set()
        assert ended.wait(1)


def test_fast_first_has_no_hedge(monkeypatch, tmp_path, hedge):
    calls = []
    def fake(*args):
        calls.append(args)
        return "spoken words"
    monkeypatch.setattr(p, "_transcribe_chunk", fake)
    assert p._hedged_transcribe_chunk(tmp_path / "fake", CONFIG, "key") == "spoken words"
    assert len(calls) == 1
    assert hedge["chunks"][0]["hedge_fired"] is False


def test_both_fail_preserves_primary_error(monkeypatch, tmp_path, hedge):
    primary = p.ProviderError("tinfoil route unavailable (TimeoutError)")
    lock = threading.Lock()
    calls = []
    def fake(*args):
        with lock:
            calls.append(1)
            number = len(calls)
        if number == 1:
            time.sleep(.05)
            raise primary
        raise p.ProviderError("secondary failure")
    monkeypatch.setattr(p, "_transcribe_chunk", fake)
    with pytest.raises(p.ProviderError) as exc:
        p._hedged_transcribe_chunk(tmp_path / "fake", CONFIG, "key")
    assert exc.value is primary
    assert len(calls) == 2
    assert hedge["chunks"][0]["ok"] is False


@pytest.mark.parametrize("refusing", [1, 2])
def test_refusal_cannot_beat_valid_other_attempt(monkeypatch, tmp_path, hedge, refusing):
    # Exercise the real refusal gate inside each candidate, not just mocked validity.
    lock = threading.Lock()
    count = 0
    def request(*args):
        nonlocal count
        with lock:
            count += 1
            number = count
        time.sleep(.035 if number == 1 else .005)
        return "I'm sorry, but I'm unable to transcribe audio." if number == refusing else "These are spoken words."
    def reject(*args):
        raise p.ProviderError("tinfoil returned assistant_refusal")
    monkeypatch.setattr(p, "_request_text", request)
    monkeypatch.setattr(p, "_recover_refusal", reject)
    assert p._hedged_transcribe_chunk(tmp_path / "fake", CONFIG, "key") == "These are spoken words."
    assert count == 2


def test_discarded_loser_cannot_start_refusal_recovery(monkeypatch, tmp_path, hedge):
    release = threading.Event()
    ended = threading.Event()
    lock = threading.Lock()
    calls = []
    def once(*args):
        with lock:
            calls.append(1)
            number = len(calls)
        if number == 1:
            release.wait(2)
            ended.set()
            return "I'm sorry, but I'm unable to transcribe audio."
        return "Valid spoken words."
    monkeypatch.setattr(p, "_request_text_once", once)
    monkeypatch.setattr(p, "_recover_refusal", lambda *args: pytest.fail("discarded loser cannot recover"))
    try:
        assert p._hedged_transcribe_chunk(tmp_path / "fake", CONFIG, "key") == "Valid spoken words."
    finally:
        release.set()
        assert ended.wait(1)
    assert len(calls) == 2
    assert voice_timing.DISCARDED.get() is None


def test_fast_failure_does_not_add_retry(monkeypatch, tmp_path, hedge):
    def fail(*args):
        raise p.ProviderError("tinfoil returned HTTP 500")
    monkeypatch.setattr(p, "_transcribe_chunk", fail)
    with pytest.raises(p.ProviderError, match="HTTP 500"):
        p._hedged_transcribe_chunk(tmp_path / "fake", CONFIG, "key")
    assert hedge["chunks"][0]["attempts"] == 1


def test_logging_failure_never_breaks_a_successful_transcription(monkeypatch):
    class BrokenJournal:
        def write(self, value):
            raise OSError("journal unavailable")
        def flush(self):
            pass
    monkeypatch.setattr(voice_timing.sys, "stderr", BrokenJournal())
    voice_timing.emit({"chunks": []}, time.perf_counter(), "ok")


@pytest.mark.parametrize("failure", [False, True])
def test_one_content_free_timing_line_on_success_and_failure(monkeypatch, capsys, failure):
    def route(*args, **kwargs):
        metrics = voice_timing.CURRENT.get()
        metrics.update(audio_seconds=40, chunk_count=2, normalize_ms=10)
        if failure:
            raise p.ProviderError("tinfoil route unavailable (TimeoutError)")
        return p.TranscriptionResult("secret fixture words", "tinfoil-attested", CONFIG.model, 100)
    monkeypatch.setattr(server, "route_transcription", route)
    monkeypatch.setattr(server, "_retain_failure", lambda *args: None)
    monkeypatch.setattr(server, "_buffer_private", lambda *args: None)
    upload = UploadFile(file=io.BytesIO(b"synthetic fixture"), filename="test.wav")
    if failure:
        with pytest.raises(HTTPException) as exc:
            server._transcribe_upload(upload, "en")
        assert exc.value.status_code == 502
    else:
        server._transcribe_upload(upload, "en")
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0].split(" ", 1)[1])
    assert row["status"] == ("error" if failure else "ok")
    assert row["audio_seconds"] == 40
    assert row["chunk_count"] == 2
    assert row["total_ms"] >= 0
    assert len(row["audio_id"]) == 12
    assert "secret" not in lines[0] and "text" not in row
    assert voice_timing.CURRENT.get() is None
