import io
import wave
from unittest.mock import Mock
import numpy as np
import pytest
from fastapi.testclient import TestClient
import speech_gate as gate
import providers
import server
from config import ProviderConfig

def wav_bytes(seconds=1):
    out=io.BytesIO()
    with wave.open(out,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
        w.writeframes(b'\0\0'*int(seconds*16000))
    return out.getvalue()

@pytest.mark.parametrize('seconds',[1,5,15])
def test_real_detector_digital_silence(seconds):
    assert gate.pcm_is_no_speech(b'\0\0'*seconds*16000)

def test_short_or_truncated_audio_is_not_discarded():
    # Short non-silent audio (a cut-off syllable) still goes to the ASR.
    assert gate.pcm_is_no_speech(np.full(1000, 300, dtype='<i2').tobytes()) is False
    assert gate.pcm_is_no_speech(b'') is False
    with pytest.raises(gate.SpeechGateError):gate.pcm_is_no_speech(b'x')

def test_short_digital_silence_tail_is_no_speech():
    # Live failure: a 30.66 s note left a 0.72 s all-zero second segment; the
    # ASR returned empty text and every retry failed "chunk 2/2".
    assert gate.pcm_is_no_speech(b'\0\0'*1000) is True
    assert gate.pcm_is_no_speech(b'\0\0'*7185) is True

@pytest.mark.parametrize('probabilities,expected',[
    ([0.01,0.7,0.01],False),([0.01,0.4,0.4],True),([0.34]*20,False),
])
def test_consecutive_evidence_preserves_short_words(monkeypatch,probabilities,expected):
    monkeypatch.setattr(gate,'speech_probabilities',lambda audio:iter(probabilities))
    assert gate.has_possible_speech(np.zeros(16000,dtype=np.float32)) is expected

def _hears_only_when_boosted(peaks):
    def probabilities(audio):
        peaks.append(float(np.max(np.abs(audio))))
        for _ in range(0,len(audio),512):
            yield 0.9 if peaks[-1] > 0.1 else 0.05
    return probabilities

def test_gain_normalized_second_pass_preserves_soft_speech(monkeypatch):
    # Soft syllables (about 20 dB above a faint room) the detector only hears
    # once the audio is boosted still count as speech.
    peaks=[]
    monkeypatch.setattr(gate,'speech_probabilities',_hears_only_when_boosted(peaks))
    rng=np.random.default_rng(1)
    audio=rng.normal(0,3,32000)
    for start in range(4000,28000,6000):
        audio[start:start+3000]+=rng.normal(0,40,3000)
    assert gate.pcm_is_no_speech(audio.astype('<i2').tobytes()) is False
    assert len(peaks)>=2 and peaks[1]>peaks[0]

def test_boosted_steady_room_noise_is_not_speech(monkeypatch):
    # wizard-voice-service#22: the gain-normalized view boosted room hum x11.6
    # and every frame read as speech. Steady noise has no voiced frames, so a
    # boosted view alone never makes it speech.
    peaks=[]
    monkeypatch.setattr(gate,'speech_probabilities',_hears_only_when_boosted(peaks))
    audio=np.random.default_rng(2).normal(0,30,int(2.65*16000))
    reading=gate.read_pcm(audio.astype('<i2').tobytes())
    assert reading.no_speech is True and reading.voiced is False
    assert len(peaks)>=2 and peaks[1]>peaks[0]  # the boosted view did hear "speech"

def test_unsure_raw_reading_of_room_noise_is_not_speech(monkeypatch):
    # The owner's note: raw Silero 0.35-0.54 on 19 of 83 frames of room noise.
    monkeypatch.setattr(gate,'speech_probabilities',lambda audio:iter([0.54 if i%4 else 0.2 for i in range(0,len(audio),512)]))
    audio=np.random.default_rng(3).normal(0,290,int(2.65*16000))
    assert gate.pcm_is_no_speech(audio.astype('<i2').tobytes()) is True

def test_clear_detector_reading_is_speech_even_without_pauses(monkeypatch):
    # Speech in steady loud noise has little level contrast; a clearly sure
    # detector on the unboosted audio is enough.
    monkeypatch.setattr(gate,'speech_probabilities',lambda audio:iter([0.95]*((len(audio)+511)//512)))
    audio=np.random.default_rng(4).normal(0,3000,32000)
    assert gate.pcm_is_no_speech(audio.astype('<i2').tobytes()) is False

def _boosted_run_probabilities(gain_seen):
    # The owner's real empty note (#22, kicked back twice): raw Silero finds
    # no run; the x11.6 boosted view finds one run, frames 30-83, mean 0.66.
    def probabilities(audio):
        boosted=float(np.max(np.abs(audio)))>0.1
        gain_seen.append(boosted)
        for index in range(0,len(audio),512):
            frame=index//512
            yield 0.66 if boosted and frame>=30 else 0.05
    return probabilities

def _mask(frames,count=83):
    mask=np.zeros(count,dtype=bool)
    mask[list(frames)]=True
    return mask

def test_isolated_voiced_frames_in_a_boosted_run_are_not_speech(monkeypatch):
    seen=[]
    monkeypatch.setattr(gate,'speech_probabilities',_boosted_run_probabilities(seen))
    audio=np.full(83*512,0.5,dtype=np.float32)  # "boosted" by the stub's reading
    assert gate.heard_speech(audio,gain=11.6,voiced=_mask([43,44,82])) is False
    assert gate.heard_speech(audio,gain=11.6,voiced=_mask([40,50,60,70,80])) is False
    # A held syllable: three voiced frames in a row (~100 ms) is speech.
    assert gate.heard_speech(audio,gain=11.6,voiced=_mask([43,44,45])) is True
    assert gate.heard_speech(audio,gain=11.6,voiced=_mask([35,36,37,38,39,60,61])) is True
    # Unboosted runs keep the old count (scattered frames still count there).
    assert gate.heard_speech(audio,gain=1.0,voiced=_mask([43,44,82])) is True

def test_owner_shaped_empty_note_with_scattered_bumps_is_no_speech(monkeypatch):
    # End to end through read_pcm: 0.33 s of zeros, room noise at about
    # -41 dB, 3 scattered frames above the room, as on the owner's note.
    seen=[]
    monkeypatch.setattr(gate,'speech_probabilities',_boosted_run_probabilities(seen))
    monkeypatch.setattr(gate,'voiced_frames',lambda audio:_mask([43,44,82],(len(audio)+511)//512))
    audio=np.random.default_rng(22).normal(0,290,83*512)
    audio[:int(0.33*16000)]=0
    reading=gate.read_pcm(np.clip(audio,-32768,32767).astype('<i2').tobytes())
    assert reading.no_speech is True
    assert seen==[False,True]  # the boosted view did find the run
    # The same note with the bumps held for 3 frames in a row is speech.
    monkeypatch.setattr(gate,'voiced_frames',lambda audio:_mask([43,44,45],(len(audio)+511)//512))
    assert gate.read_pcm(np.clip(audio,-32768,32767).astype('<i2').tobytes()).no_speech is False

def test_corrupt_audio_fails_without_becoming_no_speech(tmp_path):
    p=tmp_path/'invalid.wav';p.write_bytes(b'invalid')
    with pytest.raises(gate.SpeechGateError):gate.detect_no_speech(p)

def configure(monkeypatch):
    config=ProviderConfig(name='tinfoil',model='voxtral-small-24b',endpoint='http://127.0.0.1:3301/v1/audio/transcriptions',api_key_env='TEST_KEY',attested=True)
    monkeypatch.setattr(providers,'load_provider_config',lambda:config)
    monkeypatch.setattr(providers,'load_api_key',lambda _: 'test')
    return config

@pytest.mark.parametrize('encoding',['wav','m4a'])
def test_real_api_silence_has_no_text_and_never_calls_provider(monkeypatch,tmp_path,encoding):
    import subprocess
    configure(monkeypatch);call=Mock(side_effect=AssertionError('provider must not be called'))
    monkeypatch.setattr(providers,'_transcribe_chunk',call)
    audio=tmp_path/'zero.wav';audio.write_bytes(wav_bytes())
    if encoding=='m4a':
        encoded=tmp_path/'zero.m4a'
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(audio),'-c:a','aac',str(encoded)],check=True)
        audio=encoded
    response=TestClient(server.app).post('/v1/audio/transcriptions',files={'file':(audio.name,audio.read_bytes())})
    assert response.status_code==422
    assert response.json()=={'detail':'No speech detected'}
    call.assert_not_called()

def test_silent_part_of_long_audio_does_not_discard_speech(monkeypatch,tmp_path):
    config=configure(monkeypatch)
    monkeypatch.setattr(providers,'normalize_audio_chunks',lambda *a:[tmp_path/'one',tmp_path/'two'])
    monkeypatch.setattr(providers,'detect_no_speech',lambda p:p.name=='one')
    call=Mock(return_value='Actual spoken sentence.')
    monkeypatch.setattr(providers,'_transcribe_chunk',call)
    result=providers.transcribe(tmp_path/'source',config,api_key='test')
    assert result.text=='Actual spoken sentence.'
    assert result.model=='voxtral-small-24b' and call.call_count==1
    # #16: a slice left out on the detector's word is never hidden.
    assert result.partial is True

def test_gate_failure_does_not_call_provider_or_report_no_speech(monkeypatch,tmp_path):
    config=configure(monkeypatch)
    monkeypatch.setattr(providers,'normalize_audio_chunks',lambda *a:[tmp_path/'one'])
    monkeypatch.setattr(providers,'detect_no_speech',Mock(side_effect=gate.SpeechGateError('unavailable')))
    call=Mock();monkeypatch.setattr(providers,'_transcribe_chunk',call)
    with pytest.raises(providers.ProviderError,match='unavailable') as error:
        providers.transcribe(tmp_path/'source',config,api_key='test')
    assert not isinstance(error.value,providers.NoSpeechError)
    call.assert_not_called()

def _room_noise(seed, seconds=2.65):
    """Room murmur: hum-like tones drifting in pitch and level, plus hiss, at
    about -41 dB RMS (wizard-voice-service#22). No voice."""
    rng=np.random.default_rng(seed)
    t=np.arange(int(seconds*16000))/16000
    audio=np.zeros(t.size)
    for _ in range(8):
        f0=rng.uniform(90,250)
        audio+=np.sin(2*np.pi*f0*t*(1+0.05*np.sin(2*np.pi*rng.uniform(2,6)*t)))*(0.5+0.5*np.sin(2*np.pi*rng.uniform(1,4)*t))
    audio+=rng.normal(size=t.size)
    audio=audio/np.sqrt(np.mean(audio**2))*10**(-41/20)
    return (audio*32767).astype('<i2').tobytes()

@pytest.mark.parametrize('seed',[1,2,3,4])
def test_real_detector_room_noise_is_no_speech(seed):
    # On main the real detector heard speech in each of these (boosted view),
    # and Voxtral filled it with an invented sentence.
    reading=gate.read_pcm(_room_noise(seed))
    assert reading.no_speech is True and reading.voiced is False

def test_real_api_room_noise_never_reaches_the_provider(monkeypatch,tmp_path):
    import subprocess
    configure(monkeypatch);call=Mock(return_value='The fire broke out in the audience hall of the theater.')
    monkeypatch.setattr(providers,'_transcribe_chunk',call)
    raw=tmp_path/'room.pcm';raw.write_bytes(_room_noise(2))
    audio=tmp_path/'room.m4a'
    subprocess.run(['ffmpeg','-v','error','-y','-f','s16le','-ar','16000','-ac','1','-i',str(raw),'-c:a','aac',str(audio)],check=True)
    for _ in range(3):
        response=TestClient(server.app).post('/v1/audio/transcriptions',files={'file':(audio.name,audio.read_bytes())})
        assert response.status_code==422 and response.json()=={'detail':'No speech detected'}
    call.assert_not_called()

# Real Wizard phone AAC notes start with ~0.33 s of exact zeros and a mic
# fade-in (-76, -57, -50 dB ...). On 128596f the room level was read from those
# frames (-120 dB), so 73 of 83 frames of room noise counted as voiced and the
# note still reached Voxtral (#22, kicked back).
PHONE_FADE=(-76,-57,-50,-46,-43)
FIXTURES=__import__('pathlib').Path(__file__).parent/'fixtures'

def _phone_note(seed, speech=None, peak_db=None, fade=PHONE_FADE, room_seconds=2.3):
    rng_room=np.frombuffer(_room_noise(seed,seconds=room_seconds),'<i2').astype(np.float64)/32767
    room=rng_room.copy()
    if speech is not None:
        need=12800+speech.size+8000
        if need>room.size:
            room=np.frombuffer(_room_noise(seed,seconds=need/16000),'<i2').astype(np.float64)/32767
        room[12800:12800+speech.size]+=speech/np.max(np.abs(speech))*10**(peak_db/20)
    level=20*np.log10(np.sqrt(np.mean(room**2)))
    for index,db in enumerate(fade):
        room[index*512:(index+1)*512]*=10**((db-level)/20)
    audio=np.concatenate([np.zeros(int(0.33*16000)),room])
    return (np.clip(audio,-1,1)*32767).astype('<i2').tobytes()

def _speech(name):
    import subprocess
    raw=subprocess.run(['ffmpeg','-v','error','-i',str(FIXTURES/f'speech-{name}.opus'),'-ac','1','-ar','16000','-f','s16le','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,'<i2').astype(np.float64)/32768

@pytest.mark.parametrize('seed',range(1,9))
@pytest.mark.parametrize('fade',[PHONE_FADE,tuple(np.linspace(-76,-42,22)),()],ids=['fade','slow-fade','no-fade'])
def test_real_detector_phone_shaped_room_noise_is_no_speech(seed,fade):
    pcm=_phone_note(seed,fade=fade)
    audio=np.frombuffer(pcm,'<i2').astype(np.float32)/32768
    assert int(gate.voiced_frames(audio).sum())==0  # 73 on 128596f
    reading=gate.read_pcm(pcm)
    assert reading.no_speech is True and reading.voiced is False

def test_room_level_ignores_digital_silence_and_fade_in():
    levels=np.array([-120.0]*10+list(PHONE_FADE)+[-41.0,-42.0,-40.0]*20)
    usable=gate.room_frames(levels)
    assert not usable[:15].any() and usable[15:].all()

@pytest.mark.parametrize('seed',[1,2,3,4])
@pytest.mark.parametrize('name,peak_db',[('word',-12),('word',-20),('sentence',-1.6),('sentence',-20)])
def test_real_detector_phone_shaped_speech_is_still_heard(seed,name,peak_db):
    reading=gate.read_pcm(_phone_note(seed,_speech(name),peak_db))
    assert reading.no_speech is False and reading.voiced is True

def _aac(tmp_path,pcm,name):
    import subprocess
    raw=tmp_path/f'{name}.pcm';raw.write_bytes(pcm)
    audio=tmp_path/f'{name}.m4a'
    subprocess.run(['ffmpeg','-v','error','-y','-f','s16le','-ar','16000','-ac','1','-i',str(raw),'-c:a','aac',str(audio)],check=True)
    return audio

def test_real_api_phone_shaped_room_noise_never_reaches_the_provider(monkeypatch,tmp_path):
    configure(monkeypatch);call=Mock(return_value='The fire broke out in the audience hall of the theater.')
    monkeypatch.setattr(providers,'_transcribe_chunk',call)
    for seed in (4,7):  # after the box's mp3 normalize, both read as speech on 128596f
        audio=_aac(tmp_path,_phone_note(seed),f'room{seed}')
        for _ in range(3):
            response=TestClient(server.app).post('/v1/audio/transcriptions',files={'file':(audio.name,audio.read_bytes())})
            assert response.status_code==422 and response.json()=={'detail':'No speech detected'}
    call.assert_not_called()

@pytest.mark.parametrize('name,peak_db',[('word',-20),('sentence',-1.6)])
def test_real_api_phone_shaped_speech_is_transcribed(monkeypatch,tmp_path,name,peak_db):
    configure(monkeypatch);call=Mock(return_value='Yes.')
    monkeypatch.setattr(providers,'_transcribe_chunk',call)
    audio=_aac(tmp_path,_phone_note(1,_speech(name),peak_db),name)
    response=TestClient(server.app).post('/v1/audio/transcriptions',files={'file':(audio.name,audio.read_bytes())})
    assert response.status_code==200 and call.called
