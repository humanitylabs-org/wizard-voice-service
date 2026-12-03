"""A slice that Voxtral answers instead of transcribing is re-read with context,
and provider rate limits are waited out instead of failing the whole note."""
from pathlib import Path

import pytest

import providers

CONFIG = providers.ProviderConfig(
    name="tinfoil", model="voxtral-small-24b",
    endpoint="http://127.0.0.1:3301/v1/audio/transcriptions",
    api_key_env="TINFOIL_API_KEY", attested=True, language="en", timeout=30,
)


def _setup(monkeypatch, tmp_path, count, read):
    chunks = []
    for index in range(count):
        path = tmp_path / f"voice-{index:03d}.mp3"
        path.write_bytes(b"x")
        chunks.append(path)
    monkeypatch.setattr(providers, "normalize_audio_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(providers, "detect_no_speech", lambda chunk: False)
    monkeypatch.setattr(providers, "_audio_duration", lambda audio: 30.0)
    monkeypatch.setattr(providers, "PROVIDER_CHUNK_SECONDS", 30)
    calls = []

    def merge(parts, out):
        out.write_bytes(b"m")
        return out

    def fake(chunk, config, api_key, prompt=""):
        calls.append(chunk.stem)
        return read(chunk.stem)

    monkeypatch.setattr(providers, "_merge_chunks", merge)
    monkeypatch.setattr(providers, "_transcribe_chunk", fake)
    return calls


def _refuse():
    raise providers.ProviderError("tinfoil returned assistant_refusal")


def test_trailing_question_slice_is_reread_with_previous_slice(monkeypatch, tmp_path):
    def read(stem):
        if stem == "voice-002":
            raise providers.ProviderError("transcript expansion recovery failed")
        if stem == "context-001-002":
            return "one two three four so how would he refute this"
        return {"voice-000": "zero", "voice-001": "one two three four"}[stem]

    calls = _setup(monkeypatch, tmp_path, 3, read)
    result = providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")
    assert result.text.startswith("zero one two three four so how would he refute this")
    assert "context-001-002" in calls


def test_first_slice_rejection_uses_next_slice(monkeypatch, tmp_path):
    def read(stem):
        if stem == "voice-000":
            _refuse()
        if stem == "context-000-001":
            return "what do you think about this idea and then more words"
        return "and then more words"

    _setup(monkeypatch, tmp_path, 2, read)
    result = providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")
    assert result.text.lower().startswith("what do you think about this idea and then more words")


def test_window_that_drops_neighbour_words_is_not_accepted(monkeypatch, tmp_path):
    def read(stem):
        if stem == "voice-001":
            _refuse()
        if stem.startswith("context-"):
            return "short"
        return "a long clean neighbour reading with many words in it"

    _setup(monkeypatch, tmp_path, 2, read)
    with pytest.raises(providers.ProviderError, match=r"chunk 2/2 failed: tinfoil returned assistant_refusal"):
        providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")


def test_unrecoverable_rejection_still_fails_closed(monkeypatch, tmp_path):
    def read(stem):
        if stem in ("voice-001",) or stem.startswith("context-"):
            _refuse()
        return "fine words here"

    _setup(monkeypatch, tmp_path, 3, read)
    with pytest.raises(providers.ProviderError, match=r"chunk 2/3 failed"):
        providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")


def test_single_slice_refusal_is_unchanged(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, 1, lambda stem: _refuse())
    with pytest.raises(providers.ProviderError, match=r"^tinfoil returned assistant_refusal$"):
        providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")


def test_non_content_failures_are_not_reread(monkeypatch, tmp_path):
    def read(stem):
        if stem == "voice-001":
            raise providers.ProviderError("tinfoil returned no transcript")
        return "words"

    calls = _setup(monkeypatch, tmp_path, 3, read)
    with pytest.raises(providers.ProviderError, match=r"chunk 2/3 failed: tinfoil returned no transcript"):
        providers.transcribe(Path("in.m4a"), CONFIG, api_key="k")
    assert not any(stem.startswith("context-") for stem in calls)


def test_rate_limit_is_waited_out_on_same_route(monkeypatch, tmp_path):
    attempts = []
    sleeps = []

    def once(audio, config, api_key, prompt=""):
        attempts.append(1)
        if len(attempts) < 3:
            raise providers._RateLimited("tinfoil returned HTTP 429: Retry after 4 seconds.", 4.0)
        return "hello there"

    monkeypatch.setattr(providers, "_request_text_once", once)
    monkeypatch.setattr(providers.time, "sleep", lambda s: sleeps.append(s))
    assert providers._request_text(tmp_path / "a.mp3", CONFIG, "k") == "hello there"
    assert sleeps == [4.5, 4.5]


def test_long_rate_limit_fails_without_waiting(monkeypatch, tmp_path):
    sleeps = []

    def once(audio, config, api_key, prompt=""):
        raise providers._RateLimited("tinfoil returned HTTP 429: Retry after 90 seconds.", 90.0)

    monkeypatch.setattr(providers, "_request_text_once", once)
    monkeypatch.setattr(providers.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(providers.ProviderError, match="HTTP 429"):
        providers._request_text(tmp_path / "a.mp3", CONFIG, "k")
    assert sleeps == []


def test_retry_after_is_parsed_from_provider_detail():
    match = providers._RETRY_AFTER_RE.search("Rate limit reached for requests. Retry after 14 seconds.")
    assert match and float(match.group(1)) == 14.0
