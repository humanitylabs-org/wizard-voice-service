"""Literal uncertainty can be speech, not an assistant refusal.

Synthetic wording only; retained owner recordings stay outside this repository.
"""
from unittest.mock import MagicMock
import json

import pytest
import providers
from config import ProviderConfig

CONFIG = ProviderConfig(name='tinfoil', model='voxtral-small-24b',
    endpoint='http://127.0.0.1:3301/v1/audio/transcriptions',
    api_key_env='TEST_KEY', attested=True)
SPOKEN = ("I'm not sure what you're asking about the export settings because "
          "the old layout was rejected and the new layout is already approved.")


def setup(monkeypatch, tmp_path, first, second, duration=12):
    audio = tmp_path / 'audio.mp3'
    audio.write_bytes(b'synthetic')
    monkeypatch.setattr(providers, '_audio_duration', lambda _: duration)
    def response(text):
        r = MagicMock()
        r.__enter__.return_value = r
        r.status = 200
        r.read.return_value = json.dumps({'text': text}).encode()
        return r
    calls = MagicMock(side_effect=[response(first), response(second)])
    monkeypatch.setattr(providers.urllib.request, 'urlopen', calls)
    return audio, calls


def test_agreed_literal_uncertainty_is_verified(monkeypatch, tmp_path):
    audio, calls = setup(monkeypatch, tmp_path, SPOKEN, SPOKEN + '!')
    assert providers.is_assistant_refusal(SPOKEN)
    result = providers._transcribe_chunk(audio, CONFIG, 'synthetic')
    assert result == SPOKEN
    assert isinstance(result, providers.VerifiedSpeech)
    assert calls.call_count == 2
    assert calls.call_args.args[0].full_url == CONFIG.endpoint
    assert b'Verbatim dictation.' in calls.call_args.args[0].data
    assert SPOKEN.encode() not in calls.call_args.args[0].data


@pytest.mark.parametrize('text', [
    "I'm not sure what you're asking.",
    "I'm not sure what you're asking. Could you please provide more context or clarify your question?",
    "I'm not sure what you're asking. Please provide the audio recording and I will transcribe it for you.",
    "I'm not sure what you're asking about this particular topic today. Feel free to ask.",
    "I'm sorry, but " + SPOKEN,
    "Sorry, " + SPOKEN,
    "I'm unable to provide a transcription because the audio is not available in this conversation.",
    "I can't provide a response because the audio is not available in this conversation.",
    SPOKEN + ' I am here to help.',
])
def test_repeated_refusals_stay_closed(monkeypatch, tmp_path, text):
    audio, _ = setup(monkeypatch, tmp_path, text, text)
    with pytest.raises(providers.ProviderError, match='assistant_refusal'):
        providers._transcribe_chunk(audio, CONFIG, 'synthetic')


def test_uncertainty_requires_exact_words_not_fuzzy_agreement(monkeypatch, tmp_path):
    audio, _ = setup(monkeypatch, tmp_path, SPOKEN, SPOKEN.replace('approved', 'rejected'))
    with pytest.raises(providers.ProviderError, match='assistant_refusal'):
        providers._transcribe_chunk(audio, CONFIG, 'synthetic')


def test_uncertainty_rejects_implausible_rate(monkeypatch, tmp_path):
    audio, _ = setup(monkeypatch, tmp_path, SPOKEN, SPOKEN, duration=1)
    with pytest.raises(providers.ProviderError, match='assistant_refusal'):
        providers._transcribe_chunk(audio, CONFIG, 'synthetic')


def test_whole_job_preserves_verified_uncertainty(monkeypatch, tmp_path):
    audio, _ = setup(monkeypatch, tmp_path, SPOKEN, SPOKEN)
    monkeypatch.setattr(providers, 'detect_no_speech', lambda _: False)
    monkeypatch.setattr(providers, 'normalize_audio_chunks', lambda *_: [audio])
    assert providers.transcribe(audio, CONFIG, api_key='synthetic').text == SPOKEN


@pytest.fixture(autouse=True)
def _fixtures_stand_in_for_speech(monkeypatch):
    # The synthetic audio here stands in for speech, but Silero hears none in
    # it, so the #40 word budget would drop every stand-in reading.
    monkeypatch.setattr(providers, 'detect_speech_seconds', lambda path: 60.0)
