"""Music-only window gate (wizard-voice-service#40); never generates text.

Music the speech gate lets through comes back from the model as lyrics or
lyric-like lines. Google's YAMNet AudioSet classifier (MediaPipe float32
TFLite, Apache-2.0, 4 MB, the same file wizard-recorder vendors) scores 0.975 s
frames every 0.48 s. A window is music-only when Music or Singing dominates on
average and fewer than MIN_SPEECH_FRAMES frames hear speech standing above the
singing, so speech over music keeps its words. When the classifier is not
available the window is not skipped (the word budget in providers still
applies).
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import threading

MODEL_SHA256 = '4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf'
RATE = 16000
WIN = 15600   # YAMNet's fixed input: 0.975 s
HOP = 7680    # 0.48 s, YAMNet's own frame step
SPEECH, SINGING, MUSIC = 0, 24, 132  # yamnet_class_map.csv
MUSIC_SURE = 0.6       # mean over frames of max(Music, Singing)
SPEECH_FRAME = 0.3     # Speech this much above Singing in one frame
MIN_SPEECH_FRAMES = 2

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _interpreter():
    from ai_edge_litert.interpreter import Interpreter
    path = Path(__file__).parent / 'assets' / 'yamnet.tflite'
    if not path.is_file():
        path = Path(sys.prefix) / 'share' / 'wizard-voice-core' / 'yamnet.tflite'
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise RuntimeError('music classifier model integrity check failed')
    interpreter = Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    return (interpreter, interpreter.get_input_details()[0]['index'],
            interpreter.get_output_details()[0]['index'])


def frame_scores(audio):
    """(speech, singing, music) for each frame of 16 kHz float audio."""
    import numpy as np
    last = max(0, len(audio) - WIN)
    starts = list(range(0, last + 1, HOP))
    if starts[-1] != last:
        starts.append(last)
    out = []
    with _lock:
        interpreter, given, taken = _interpreter()
        for start in starts:
            window = audio[start:start + WIN]
            if len(window) < WIN:
                window = np.pad(window, (0, WIN - len(window)))
            interpreter.set_tensor(given, np.ascontiguousarray(window, dtype=np.float32))
            interpreter.invoke()
            scores = interpreter.get_tensor(taken)[0]
            out.append((float(scores[SPEECH]), float(scores[SINGING]), float(scores[MUSIC])))
    return out


def music_only(audio) -> bool:
    """True when the audio is music (sung or not) with no speech above it.
    False whenever the classifier cannot run."""
    if len(audio) == 0:
        return False
    try:
        frames = frame_scores(audio)
    except Exception as exc:  # noqa: BLE001 - never drop audio because the classifier is missing
        print(f'wizard-stt music-gate unavailable: {type(exc).__name__}', file=sys.stderr, flush=True)
        return False
    music = sum(max(singing, tune) for _, singing, tune in frames) / len(frames)
    speech = sum(1 for talk, singing, _ in frames if talk - singing >= SPEECH_FRAME)
    return music >= MUSIC_SURE and speech < MIN_SPEECH_FRAMES
