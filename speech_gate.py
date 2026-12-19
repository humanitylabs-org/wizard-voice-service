"""Conservative, local speech-presence gate; never generates transcript text.

Silero's ONNX weights are vendored with their MIT licence and pinned by digest.
Anything uncertain is sent to the configured ASR. This is not a word detector.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

MODEL_SHA256 = '1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
SPEECH_POSSIBLE = 0.35
# Two 32ms frames preserve short words; isolated detector spikes are not speech.
MIN_SPEECH_FRAMES = 2
MIN_SAMPLES = 8000
# Silero's carried state can under-read a long, very loud slice for its whole
# length (wizard-voice-service#16: 0.596 peak over 27 s of clear speech, while
# fresh 5 s windows of the same audio read 0.968). Before calling audio silent,
# re-read it in short windows, each with fresh state.
WINDOW_SAMPLES = 5 * 16000
WINDOW_STEP = WINDOW_SAMPLES // 2
# Louder than this (RMS) is real sound: a sliced note sends it to the provider
# even when the detector reads no speech (see providers._chunk_text).
LOUD_RMS = 0.01  # -40 dBFS
# wizard-voice-service#22: a 2.6 s note of room hum (-41 dB RMS) read as
# speech, because Silero gives steady room noise 0.35-0.54 and, boosted x11.6
# by the gain-normalized view, 0.6-0.9 on every frame; Voxtral then invented a
# sentence. Detector evidence alone is therefore not enough. A run of possible
# speech counts only when Silero is clearly sure of it on (near) unboosted
# audio, or when its frames stand out above the room level around them the way
# syllables do (soft speech over -41 dB room noise stands 15-19 dB above it;
# steady room noise about 3 dB).
SPEECH_CLEAR = 0.8          # mean probability over a run on unboosted audio
CLEAR_MAX_GAIN = 4.0        # a view boosted more than this (12 dB) is never "clearly sure"
VOICE_ABOVE_ROOM_DB = 10.0  # a voiced frame is this far above the room level
ROOM_PERCENTILE = 10        # the room level: the quieter frames around them
# About 100 ms of voicing: a short word has it, a knock or click (one or two
# frames) does not.
MIN_VOICED_FRAMES = 3
FRAME = 512
# Real phone notes start with ~0.33 s of exact-zero samples and then a mic
# fade-in (-76, -57, -50 dB ...) before the room is heard (#22, kicked back).
# Taken as "the room", those frames put it at -120 dB and every frame of room
# noise then read as voiced. The room level therefore ignores frames below
# ROOM_FLOOR_DB (digital silence) and the fade-in after the start and
# after each such stretch: frames still more than LEAD_IN_BELOW_DB under the
# note's typical level, at least LEAD_IN_MIN_FRAMES and at most
# LEAD_IN_MAX_FRAMES of them.
ROOM_FLOOR_DB = -90.0
LEAD_IN_BELOW_DB = 6.0
LEAD_IN_MIN_FRAMES = 5   # 160 ms
LEAD_IN_MAX_FRAMES = 31  # 1 s
MIN_ROOM_FRAMES = 8

class SpeechGateError(RuntimeError):
    pass

@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort
    path = Path(__file__).parent / 'assets' / 'silero_vad.onnx'
    if not path.is_file():
        path = Path(sys.prefix) / 'share' / 'wizard-voice-core' / 'silero_vad.onnx'
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise SpeechGateError('speech detector model integrity check failed')
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])

def speech_probabilities(audio):
    import numpy as np
    session = _session()
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, 64), dtype=np.float32)
    for offset in range(0, len(audio), 512):
        chunk = audio[offset:offset+512]
        if len(chunk) < 512:
            chunk = np.pad(chunk, (0, 512-len(chunk)))
        frame = np.concatenate([context, chunk.reshape(1, -1)], axis=1)
        output, state = session.run(None, {'input': frame, 'state': state, 'sr': np.array(16000, dtype=np.int64)})
        context = frame[:, -64:]
        yield float(output[0][0])

_serial_probabilities = speech_probabilities

def max_speech_probability(audio, *, stop_at: float = 1.1) -> float:
    maximum = 0.0
    for probability in speech_probabilities(audio):
        maximum = max(maximum, probability)
        if maximum >= stop_at:
            break
    return maximum

def has_possible_speech(audio) -> bool:
    consecutive = 0
    for probability in speech_probabilities(audio):
        consecutive = consecutive + 1 if probability >= SPEECH_POSSIBLE else 0
        if consecutive >= MIN_SPEECH_FRAMES:
            return True
    return False

def frame_levels(audio):
    """Energy of each 32 ms detector frame, in dB."""
    import numpy as np
    count = (len(audio) + FRAME - 1) // FRAME
    frames = np.pad(audio, (0, count * FRAME - len(audio))).reshape(count, FRAME).astype(np.float64)
    return 10 * np.log10(np.mean(np.square(frames), axis=1) + 1e-12)

def room_frames(levels):
    """Frames that can tell the room level: not digital silence or a closed
    mic, and not the fade-in after the start or after such a stretch."""
    import numpy as np
    live = levels >= ROOM_FLOOR_DB
    usable = live.copy()
    if not live.any():
        return usable
    typical = float(np.median(levels[live]))
    index, count = 0, len(levels)
    while index < count:
        if index == 0 or not live[index - 1]:
            while index < count and not live[index]:
                index += 1
            skipped = 0
            while (index < count and skipped < LEAD_IN_MAX_FRAMES
                   and (skipped < LEAD_IN_MIN_FRAMES or levels[index] < typical - LEAD_IN_BELOW_DB)):
                if not live[index]:
                    break
                usable[index] = False
                index += 1
                skipped += 1
            continue
        index += 1
    return usable

def voiced_frames(audio):
    """Frames that stand VOICE_ABOVE_ROOM_DB above the room around them (the
    quieter frames of the surrounding ~5 s), the way syllables do. Read from
    the audio's own levels, so no gain changes it."""
    import numpy as np
    levels = frame_levels(audio)
    usable = room_frames(levels)
    live = levels >= ROOM_FLOOR_DB
    block = max(1, WINDOW_SAMPLES // FRAME)
    voiced = np.zeros(len(levels), dtype=bool)
    for start in range(0, max(1, len(levels) - block // 2), max(1, block // 2)):
        part = levels[start:start + block]
        for mask in (usable[start:start + block], live[start:start + block], None):
            if mask is None or int(mask.sum()) >= MIN_ROOM_FRAMES:
                break
        room = float(np.percentile(part if mask is None else part[mask], ROOM_PERCENTILE))
        voiced[start:start + block] |= part >= room + VOICE_ABOVE_ROOM_DB
    return voiced

def speech_runs(audio):
    """Yields (start, end, mean probability) for each run of >=
    MIN_SPEECH_FRAMES consecutive frames the detector reads as possible
    speech, as soon as the run ends, so a caller can stop early."""
    start, total, index = None, 0.0, -1
    for index, probability in enumerate(speech_probabilities(audio)):
        if probability >= SPEECH_POSSIBLE:
            if start is None:
                start, total = index, 0.0
            total += probability
            continue
        if start is not None and index - start >= MIN_SPEECH_FRAMES:
            yield start, index, total / (index - start)
        start = None
    end = index + 1
    if start is not None and end - start >= MIN_SPEECH_FRAMES:
        yield start, end, total / (end - start)

def longest_stretch(mask) -> int:
    """Length of the longest stretch of consecutive True frames."""
    longest = current = 0
    for value in mask:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest

def heard_speech(audio, *, gain: float = 1.0, voiced=None) -> bool:
    """Possible speech the detector is clearly sure of on (near) unboosted
    audio, or that is voiced: at least MIN_VOICED_FRAMES of the run's frames
    stand out above the room (#22). `gain` is how much `audio` was boosted.
    On a boosted view (gain > CLEAR_MAX_GAIN) those frames must be
    consecutive, held like a syllable (~100 ms): the owner's real empty phone
    note had one long boosted run with exactly 3 scattered frames above the
    room (bumps, not syllables), while his real speech holds 5+ in a row."""
    for start, end, mean in speech_runs(audio):
        if gain <= CLEAR_MAX_GAIN and mean >= SPEECH_CLEAR:
            return True
        if voiced is None:
            voiced = voiced_frames(audio)
        run = voiced[start:end]
        if gain > CLEAR_MAX_GAIN:
            if longest_stretch(run) >= MIN_VOICED_FRAMES:
                return True
        elif int(run.sum()) >= MIN_VOICED_FRAMES:
            return True
    return False

def has_possible_speech_in_windows(audio, *, gain: float = 1.0) -> bool:
    """Short overlapping windows, each read with fresh detector state."""
    if len(audio) <= WINDOW_SAMPLES:
        return False  # The whole-audio pass already was a fresh short read.
    for start in range(0, len(audio) - WINDOW_STEP, WINDOW_STEP):
        if heard_speech(audio[start:start + WINDOW_SAMPLES], gain=gain):
            return True
    return False

@dataclass(frozen=True)
class SpeechReading:
    no_speech: bool
    digital_silence: bool = False
    rms: float = 0.0
    # Some frames stand out above the room the way speech does (#22). A loud
    # slice the detector reads as silent reaches the provider only when voiced.
    voiced: bool = True
    # Music with no speech above it (#40): the model would fill it with lyrics.
    music: bool = False

    def __bool__(self) -> bool:  # truthy exactly when the gate reads no speech
        return self.no_speech

    @property
    def loud(self) -> bool:
        return self.rms >= LOUD_RMS

def pcm_is_no_speech(pcm: bytes) -> bool:
    return read_pcm(pcm).no_speech

def read_pcm(pcm: bytes) -> SpeechReading:
    import numpy as np
    if len(pcm) % 2:
        raise SpeechGateError('invalid decoded audio')
    audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
    if len(audio) == 0:
        return SpeechReading(False)
    peak = float(np.max(np.abs(audio)))
    if peak == 0:
        # Exact digital silence carries no word at any length. Recordings just
        # past a segment boundary (e.g. 30.66 s with 30 s segments) leave a
        # sub-second all-zero tail; sending it to the ASR returned an empty
        # transcript and failed the whole note on every retry.
        return SpeechReading(True, digital_silence=True)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if len(audio) < MIN_SAMPLES:
        return SpeechReading(False, rms=rms)  # Preserve short words and cut-off syllables.
    mask = voiced_frames(audio)
    voiced = int(mask.sum()) >= MIN_VOICED_FRAMES
    if heard_speech(audio, voiced=mask):
        return SpeechReading(False, rms=rms, voiced=voiced)
    # A second, gain-normalized view protects softly spoken audio from being
    # discarded; boosted room noise alone never counts (#22).
    gain = min(1000.0, max(1.0, 0.8 / peak))
    louder = audio * gain if gain > 1.0 else audio
    if gain > 1.0 and heard_speech(louder, gain=gain, voiced=mask):
        return SpeechReading(False, rms=rms, voiced=voiced)
    if has_possible_speech_in_windows(louder, gain=gain):
        return SpeechReading(False, rms=rms, voiced=voiced)
    return SpeechReading(True, rms=rms, voiced=voiced)

# wizard-voice-service#40: quiet room tone and music the gate let through
# (Silero never above 0.13 on them) came back from Voxtral as a 46-52 word
# Wikipedia paragraph or lyric-like lines per second of speech it heard, where
# real speech runs 2.7-3.2 words per second. A reading with far more words
# than speech is invented: more than MAX_WORDS_PER_SPEECH_SECOND per second of
# frames Silero is sure of (unboosted, fresh state per window), with at least
# MIN_WORDS_SECONDS allowed so a lone word or a short phrase always stays.
SPEECH_SURE = 0.5
MAX_WORDS_PER_SPEECH_SECOND = 6
MIN_WORDS_SECONDS = 2.0

def speech_seconds(audio) -> float:
    """Seconds of frames Silero reads at SPEECH_SURE or more on unboosted
    audio, each WINDOW_SAMPLES window read with fresh state (#16)."""
    windows = [audio[start:start + WINDOW_SAMPLES] for start in range(0, len(audio), WINDOW_SAMPLES)]
    if speech_probabilities is not _serial_probabilities:  # a test's stand-in detector
        readings = [list(speech_probabilities(window)) for window in windows]
    else:
        readings = window_probabilities(windows)
    return sum(sum(p >= SPEECH_SURE for p in probs) for probs in readings) * FRAME / 16000

def window_probabilities(windows):
    """speech_probabilities() of each window, every window with fresh state,
    read side by side as one batch (wizard-voice-service#51): the same numbers
    with a third of the detector calls, since the windows share no state."""
    import numpy as np
    if not windows:
        return []
    session = _session()
    counts = [(len(window) + FRAME - 1) // FRAME for window in windows]
    steps = max(counts)
    batch = np.zeros((len(windows), steps * FRAME), dtype=np.float32)
    for row, window in enumerate(windows):
        batch[row, :len(window)] = window
    state = np.zeros((2, len(windows), 128), dtype=np.float32)
    context = np.zeros((len(windows), 64), dtype=np.float32)
    out = np.zeros((len(windows), steps), dtype=np.float32)
    for step in range(steps):
        # Padding after a short window comes later than its own frames, so its
        # readings are the same as when it is read alone (the state only runs forward).
        frame = np.concatenate([context, batch[:, step * FRAME:(step + 1) * FRAME]], axis=1)
        output, state = session.run(None, {'input': frame, 'state': state, 'sr': np.array(16000, dtype=np.int64)})
        context = frame[:, -64:]
        out[:, step] = output[:, 0]
    return [[float(p) for p in out[row, :counts[row]]] for row in range(len(windows))]

def max_words(seconds: float) -> int:
    """Most words a reading of audio with `seconds` of speech can hold."""
    return int(MAX_WORDS_PER_SPEECH_SECOND * max(seconds, MIN_WORDS_SECONDS))

def _decode(source: Path) -> bytes:
    with tempfile.TemporaryDirectory(prefix='wizard-vad-') as directory:
        output = Path(directory) / 'audio.pcm'
        result = subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-i', str(source),
            '-map', '0:a:0', '-ac', '1', '-ar', '16000', '-f', 's16le', str(output),
        ], capture_output=True, timeout=300, check=False)
        if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
            raise SpeechGateError('audio speech detection failed')
        return output.read_bytes()

def detect_speech_seconds(source: Path) -> float:
    """speech_seconds() of an audio file."""
    import numpy as np
    try:
        pcm = _decode(source)
        if len(pcm) % 2:
            raise SpeechGateError('invalid decoded audio')
        return speech_seconds(np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0)
    except SpeechGateError:
        raise
    except Exception as exc:
        raise SpeechGateError('audio speech detector unavailable') from exc

def detect_no_speech(source: Path) -> SpeechReading:
    """Truthy when the file holds no speech; also says whether it is digital
    silence and how loud it is, so a sliced note can keep loud audio."""
    try:
        pcm = _decode(source)
        reading = read_pcm(pcm)
        if reading.no_speech or len(pcm) < MIN_SAMPLES * 2:
            return reading
        import numpy as np
        import music_gate
        if music_gate.music_only(np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0):
            print('wizard-stt music-only window skipped', file=sys.stderr, flush=True)
            return replace(reading, no_speech=True, voiced=False, music=True)
        return reading
    except SpeechGateError:
        raise
    except Exception as exc:
        raise SpeechGateError('audio speech detector unavailable') from exc
