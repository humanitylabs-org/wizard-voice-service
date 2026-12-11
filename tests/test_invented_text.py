"""wizard-voice-service#40: quiet room tone and music the speech gate let
through came back from Voxtral as a Wikipedia paragraph or lyric-like lines
(46-52 words per second of speech Silero heard; real speech 2.7-3.2). A
reading with far more words than speech is dropped after the provider call.
All audio here is synthetic or the repo's synthetic TTS fixtures."""
import subprocess
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

import providers
import server
import speech_gate as gate
from speech_gate import SpeechReading
from test_speech_gate import _room_noise, _speech, configure

SR = 16000
# A paragraph like the one Voxtral invented on three quiet windows (52 words).
INVENTED = ('The club was founded in eighteen ninety nine by a group of Swiss English and '
            'Catalan footballers led by Joan Gamper and has since become a symbol of Catalan '
            'culture and nationalism hence the motto more than a club which is known around '
            'the world among supporters of the game everywhere today and tomorrow too')
LYRICS = ' '.join(['oh baby hold me close tonight under the silver moon'] * 4)  # 40 words


def _music(seconds, seed=0, sung=False):
    """A chord progression with plucked notes and hi-hats; `sung` adds a
    vibrato vowel line over it. Unit RMS."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    out = np.zeros(t.size)
    roots, beat = [220, 196, 174.6, 261.6], 0.5
    for i in range(int(seconds / beat)):
        a, b = int(i * beat * SR), min(t.size, int((i + 1) * beat * SR))
        root, tt = roots[(i // 4) % 4], t[a:b] - t[a]
        env = np.exp(-3 * tt)
        for k, ratio in enumerate([1, 1.26, 1.5, 2]):
            for h in range(1, 5):
                out[a:b] += env * np.sin(2 * np.pi * root * ratio * h * tt) / h / (k + 1)
        out[a:b] += rng.normal(size=b - a) * np.exp(-40 * tt) * 0.8
        if sung:
            f = root * 2 * (1 + 0.02 * np.sin(2 * np.pi * 5.5 * tt))
            out[a:b] += 1.5 * sum(np.sin(2 * np.pi * f * h * tt) * np.exp(-((f * h - 700) / 300) ** 2)
                                  for h in range(1, 10))
    return out / np.sqrt(np.mean(out ** 2))


def _room(seconds, db, seed=1):
    room = np.frombuffer(_room_noise(seed, seconds), '<i2').astype(np.float64) / 32767
    return room / np.sqrt(np.mean(room ** 2)) * 10 ** (db / 20)


def _pcm(audio):
    return (np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes()


def _float(pcm):
    return np.frombuffer(pcm, '<i2').astype(np.float32) / 32768


def _with_speech(base, speech, db, at=1.0):
    out = base.copy()
    start = int(at * SR)
    part = speech[:out.size - start]
    out[start:start + part.size] += part / np.sqrt(np.mean(speech ** 2)) * 10 ** (db / 20)
    return out


def _m4a(tmp_path, pcm, name='window'):
    raw = tmp_path / f'{name}.pcm'
    raw.write_bytes(pcm)
    audio = tmp_path / f'{name}.m4a'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', '16000', '-ac', '1',
                    '-i', str(raw), '-c:a', 'aac', str(audio)], check=True)
    return audio


def _gate_lets_it_through(monkeypatch):
    # The owner's four windows passed the gate (no_speech=False) although
    # Silero never reached 0.13 on the quiet ones; play that verdict.
    monkeypatch.setattr(providers, 'detect_no_speech', lambda path: SpeechReading(False, rms=0.005))


def _post(audio):
    return TestClient(server.app).post('/v1/audio/transcriptions',
                                       files={'file': (audio.name, audio.read_bytes())})


def test_word_budget_has_a_floor_for_short_phrases():
    assert gate.max_words(0) == 12 and gate.max_words(1.5) == 12
    assert gate.max_words(10) == 60


def test_room_tone_and_a_music_bed_hold_no_sure_speech():
    quiet = _room(20, -46) + _music(20) * 10 ** (-52 / 20)
    assert gate.speech_seconds(_float(_pcm(quiet))) == 0.0


@pytest.mark.parametrize('name,audio,text', [
    ('room tone -45 dBFS', lambda: _room(20, -45), INVENTED),
    ('room tone + faint music bed', lambda: _room(20, -46) + _music(20, 1) * 10 ** (-52 / 20), INVENTED),
    ('sung music window', lambda: _room(20, -55) + _music(20, 2, sung=True) * 10 ** (-28 / 20), LYRICS),
])
def test_invented_text_on_a_window_with_no_speech_is_no_speech(monkeypatch, tmp_path, name, audio, text):
    configure(monkeypatch)
    _gate_lets_it_through(monkeypatch)
    call = Mock(return_value=text)
    monkeypatch.setattr(providers, '_transcribe_chunk', call)
    response = _post(_m4a(tmp_path, _pcm(audio())))
    assert call.called  # the provider was asked; its answer is what gets dropped
    assert response.status_code == 422 and response.json() == {'detail': 'No speech detected'}


def test_speech_over_music_keeps_its_words(monkeypatch, tmp_path):
    configure(monkeypatch)
    speech = np.tile(_speech('sentence'), 3)
    words = ' '.join(['word'] * int(3 * speech.size / SR))  # ~3 words per second, like real speech
    mixed = _with_speech(_room(20, -55) + _music(20, 3) * 10 ** (-40 / 20), speech, -27)
    monkeypatch.setattr(providers, '_transcribe_chunk', Mock(return_value=words))
    response = _post(_m4a(tmp_path, _pcm(mixed)))
    assert response.status_code == 200 and response.json()['text'] == words


def test_lone_soft_word_in_a_quiet_room_is_kept(monkeypatch, tmp_path):
    configure(monkeypatch)
    soft = _with_speech(_room(6, -55, seed=2), _speech('word'), -45)
    monkeypatch.setattr(providers, '_transcribe_chunk', Mock(return_value='Hello.'))
    detector = Mock(side_effect=AssertionError('a short reading needs no extra detector pass'))
    monkeypatch.setattr(providers, 'detect_speech_seconds', detector)
    response = _post(_m4a(tmp_path, _pcm(soft)))
    assert response.status_code == 200 and response.json()['text'] == 'Hello.'


def test_an_invented_slice_of_a_long_note_is_left_out_and_marked_partial(monkeypatch, tmp_path):
    configure(monkeypatch)
    chunks = [tmp_path / 'one.mp3', tmp_path / 'two.mp3']
    for chunk in chunks:
        chunk.write_bytes(b'x')
    monkeypatch.setattr(providers, 'normalize_audio_chunks', lambda source, directory: chunks)
    monkeypatch.setattr(providers, 'detect_no_speech', lambda path: SpeechReading(False, rms=0.05))
    monkeypatch.setattr(providers, '_audio_duration', lambda path: 30.0)
    monkeypatch.setattr(providers, 'detect_speech_seconds', lambda path: 14.0 if path.name == 'one.mp3' else 0.0)
    real = ' '.join(['spoken'] * 40)
    monkeypatch.setattr(providers, '_transcribe_chunk',
                        lambda audio, *a, **k: real if audio.name == 'one.mp3' else INVENTED)
    result = providers.transcribe(tmp_path / 'note.m4a', providers.load_provider_config(), api_key='test')
    assert result.text == real and result.partial is True and result.dropped_seconds == 30.0


# Music-only windows are skipped before the provider call (YAMNet, LiteRT).
def _litert():
    pytest.importorskip('ai_edge_litert')


@pytest.mark.parametrize('sung', [False, True])
def test_music_only_window_is_music(sung):
    _litert()
    import music_gate
    audio = (_room(20, -55) + _music(20, 2, sung=sung) * 10 ** (-28 / 20)).astype(np.float32)
    assert music_gate.music_only(audio) is True


@pytest.mark.parametrize('below', [10, 15])
def test_speech_over_music_is_not_music_only(below):
    _litert()
    import music_gate
    speech = np.tile(_speech('sentence'), 3)
    audio = _with_speech(_room(20, -55) + _music(20, 3, sung=True) * 10 ** ((-27 - below) / 20), speech, -27)
    assert music_gate.music_only(audio.astype(np.float32)) is False
    assert music_gate.music_only(_speech('word').astype(np.float32)) is False


def test_sung_music_window_never_reaches_the_provider(monkeypatch, tmp_path):
    _litert()
    configure(monkeypatch)
    call = Mock(return_value='oh baby hold me close tonight')
    monkeypatch.setattr(providers, '_transcribe_chunk', call)
    audio = _m4a(tmp_path, _pcm(_room(20, -55) + _music(20, 2, sung=True) * 10 ** (-28 / 20)))
    response = _post(audio)
    assert response.status_code == 422 and response.json() == {'detail': 'No speech detected'}
    call.assert_not_called()


def test_music_gate_never_drops_audio_when_the_classifier_is_missing(monkeypatch):
    import music_gate
    monkeypatch.setattr(music_gate, 'frame_scores', Mock(side_effect=ImportError('no runtime')))
    assert music_gate.music_only(np.ones(32000, dtype=np.float32)) is False
