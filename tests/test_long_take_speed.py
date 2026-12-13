"""Long takes (wizard-agent-service#935): slices cut in linear time, deadline grows with length."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

import providers


def _commands(monkeypatch, tmp_path, start, end):
    seen = []

    def run(cmd, **kwargs):
        seen.append(cmd)
        Path(cmd[-1]).write_bytes(b"x")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(providers.subprocess, "run", run)
    providers._render_span(tmp_path / "in.mp3", start, end, tmp_path / "out.mp3")
    return seen[0]


def test_render_span_seeks_input_then_exact_output(monkeypatch, tmp_path):
    cmd = _commands(monkeypatch, tmp_path, 600.0, 634.0)
    i = cmd.index("-i")
    seeks = [n for n, arg in enumerate(cmd) if arg == "-ss"]
    assert len(seeks) == 2 and seeks[0] < i < seeks[1]
    assert cmd[seeks[0] + 1] == "595.000000"  # fast input seek to start - pre
    assert cmd[seeks[1] + 1] == "5.000000"  # exact output seek over the pre-roll
    assert cmd[cmd.index("-t") + 1] == "34.000000"


@pytest.mark.parametrize("start,after", [(0.0, "0.000000"), (3.0, "3.000000"), (5.0, "5.000000")])
def test_render_span_near_file_start_seeks_output_only(monkeypatch, tmp_path, start, after):
    # start - pre == 0: an input `-ss 0` would change the first ~0.8 s of decoded audio.
    cmd = _commands(monkeypatch, tmp_path, start, start + 30)
    seeks = [n for n, arg in enumerate(cmd) if arg == "-ss"]
    assert len(seeks) == 1 and seeks[0] > cmd.index("-i")
    assert cmd[seeks[0] + 1] == after


def test_render_span_failure_still_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(providers.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "boom"))
    with pytest.raises(providers.ProviderError):
        providers._render_span(tmp_path / "in.mp3", 120.0, 150.0, tmp_path / "out.mp3")


def _pcm(path: Path) -> bytes:
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-"],
                          capture_output=True, check=True).stdout


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not on PATH")
@pytest.mark.parametrize("start", [0.0, 3.0, 120.0])
def test_hybrid_cut_decodes_like_output_seek(tmp_path, start):
    source = tmp_path / "take.mp3"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "sine=f=330:d=180",
                    "-f", "lavfi", "-i", "anoisesrc=a=0.05:d=180:seed=7",
                    "-filter_complex", "amix=inputs=2", "-ar", "16000", "-ac", "1",
                    "-c:a", "libmp3lame", "-b:a", "64k", str(source)], check=True)
    old = tmp_path / "old.mp3"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(source),
                    "-ss", f"{start:.6f}", "-t", "34.000000", "-c:a", "libmp3lame", "-b:a", "64k", str(old)],
                   check=True)
    new = tmp_path / "new.mp3"
    providers._render_span(source, start, start + 34.0, new)
    assert _pcm(new) == _pcm(old)  # same decoded samples as the old output-seek cut


def _cfg(timeout=300):
    return providers.ProviderConfig(name="openai-compatible", model="m", endpoint="http://x/v1",
                                    api_key_env="", attested=False, timeout=timeout)


def test_short_notes_keep_todays_deadline():
    assert providers._request_budget(_cfg(), 0) == 300
    assert providers._request_budget(_cfg(), providers.WHOLE_NOTE_SECONDS) == 300


def test_long_takes_get_fifteen_seconds_per_extra_minute():
    assert providers._request_budget(_cfg(), providers.WHOLE_NOTE_SECONDS + 60) == pytest.approx(315)
    hour = providers._request_budget(_cfg(), 3600)
    assert hour == pytest.approx(300 + (3600 - providers.WHOLE_NOTE_SECONDS) * 0.25)
    assert hour >= 300 + 14 * 60


def test_whole_duration_reads_normalized_whole_file(monkeypatch, tmp_path):
    whole = tmp_path / "voice-whole.mp3"
    seen = []
    monkeypatch.setattr(providers, "_audio_duration", lambda path: seen.append(path) or 1080.0)
    segments = providers.ContextSegments([tmp_path / "a.mp3", tmp_path / "b.mp3"], whole, [(0, 1), (1, 2)])
    assert providers._whole_duration(segments) == 1080.0
    assert providers._whole_duration([whole]) == 1080.0
    assert seen == [whole, whole]


def test_whole_duration_falls_back_to_zero(monkeypatch, tmp_path):
    def fail(path):
        raise providers.ProviderError("no duration")

    monkeypatch.setattr(providers, "_audio_duration", fail)
    assert providers._whole_duration([tmp_path / "x.mp3"]) == 0.0


def test_deadline_starts_after_normalization(monkeypatch, tmp_path):
    """Slow normalization of a long take must not eat the provider deadline."""
    clock = [1000.0]
    monkeypatch.setattr(providers.time, "monotonic", lambda: clock[0])
    whole = tmp_path / "voice-whole.mp3"
    whole.write_bytes(b"x")

    def normalize(source, directory, **kw):
        clock[0] += 250.0  # normalization took 250 s of a 300 s timeout
        return [whole]

    deadlines = []
    monkeypatch.setattr(providers, "normalize_audio_chunks", normalize)
    monkeypatch.setattr(providers, "_audio_duration", lambda path: 60.0)
    monkeypatch.setattr(providers, "_gate", lambda chunk: providers._reading(False))

    def segment(chunk, config, api_key, prompt="", *, deadline=None, **kw):
        deadlines.append(deadline)
        raise providers.ProviderError("stop here")

    monkeypatch.setattr(providers, "_transcribe_segment", segment)
    config = providers.ProviderConfig(name="openai-compatible", model="m",
                                      endpoint="http://transcriber:8000/v1/audio/transcriptions",
                                      api_key_env="", attested=False, timeout=300)
    with pytest.raises(providers.ProviderError):
        providers.transcribe(tmp_path / "in.m4a", config, api_key="k")
    assert deadlines == [1000.0 + 250.0 + 300.0]


def _segment_stubs(monkeypatch, render):
    monkeypatch.setattr(providers, "_audio_duration", lambda path: 300.0)
    monkeypatch.setattr(providers, "_quiet_levels", lambda path: None)
    monkeypatch.setattr(providers, "_pause_centres", lambda path: [])
    monkeypatch.setattr(providers, "_quiet_point", lambda levels, target, radius: target)
    monkeypatch.setattr(providers, "_render_span", render)
    monkeypatch.setattr(providers, "CUT_WORKERS", 4)


def test_parallel_cuts_keep_slice_order(monkeypatch, tmp_path):
    rendered = {}

    def render(audio, start, end, out):
        rendered[out.name] = (start, end)

    _segment_stubs(monkeypatch, render)
    parts = providers._segment_audio(tmp_path / "voice-whole.mp3", target_seconds=30)
    assert [p.name for p in parts] == [f"voice-whole-split{i}.mp3" for i in range(len(parts))]
    assert [rendered[p.name] for p in parts] == parts.spans
    assert len(parts) > 5 and parts.spans[0][0] == 0.0 and parts.spans[-1][1] == 300.0


def test_parallel_cut_failure_fails_the_request(monkeypatch, tmp_path):
    def render(audio, start, end, out):
        if start > 100:
            raise providers.ProviderError("context segment could not be prepared")

    _segment_stubs(monkeypatch, render)
    with pytest.raises(providers.ProviderError, match="could not be prepared"):
        providers._segment_audio(tmp_path / "voice-whole.mp3", target_seconds=30)


def test_cut_slots_are_shared_across_requests(monkeypatch, tmp_path):
    import threading as _t
    import time as _time
    lock = _t.Lock()
    state = {"now": 0, "peak": 0}

    def render(audio, start, end, out):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        _time.sleep(0.01)
        with lock:
            state["now"] -= 1

    _segment_stubs(monkeypatch, render)
    monkeypatch.setattr(providers, "_CUT_SLOTS", _t.BoundedSemaphore(2))
    takes = [_t.Thread(target=providers._segment_audio, args=(tmp_path / f"take{i}.mp3",),
                       kwargs={"target_seconds": 30}) for i in range(3)]
    for take in takes:
        take.start()
    for take in takes:
        take.join()
    assert state["peak"] == 2
