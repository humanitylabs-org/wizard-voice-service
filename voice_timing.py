"""Content-free request timing, propagated to bounded provider workers.

One ``wizard_voice_timing {json}`` line per transcription request: audio seconds,
normalise ms, per-slice provider ms, hedge fired/won, attempts, status and a short
audio id. Never transcript text (wizard-voice-service#21)."""
from contextvars import ContextVar
import json
import sys
import time
from threading import Event

CURRENT: ContextVar[dict | None] = ContextVar("voice_timing", default=None)
CHUNK: ContextVar[int | None] = ContextVar("voice_chunk", default=None)
DISCARDED: ContextVar[Event | None] = ContextVar("voice_discarded", default=None)


def emit(metrics, started, status):
    # Snapshot nested entries: discarded hedge workers never mutate a logged row.
    try:
        row = dict(metrics, event="wizard_voice_timing", schema=1, status=status,
                   total_ms=round((time.perf_counter() - started) * 1000, 1))
        row["chunks"] = [dict(chunk) for chunk in list(row.get("chunks") or [])]
        print("wizard_voice_timing " + json.dumps(row, separators=(",", ":")),
              file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        # Diagnostics must not turn a valid transcription into a client retry.
        pass
