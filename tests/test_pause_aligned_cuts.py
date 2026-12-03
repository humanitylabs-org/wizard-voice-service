"""Regression: long dictation must be cut in a pause, never mid-word.

Live failure (17 Oct 2026): a ~31 s note was split at exactly 30.000 s while
The speaker was saying "meaning". Segment 1 ended "...rely on the M." and segment 2
began "of a word"; the words across the cut were lost.
"""
import shutil
import subprocess

import numpy as np
import pytest

import providers


def _speechy(seconds, frame=0.02):
    return np.full(int(round(seconds / frame)), 1e6)


def test_cut_lands_in_the_pause_before_the_boundary():
    energies = _speechy(40.0)
    # A clear pause from 26.0 s to 26.6 s, speech straight through 30 s.
    energies[1300:1330] = 10.0
    cuts = providers.choose_pause_cuts(energies, 30.0)
    assert len(cuts) == 1
    assert 26.0 <= cuts[0] <= 26.6


def test_segments_never_exceed_the_provider_limit():
    energies = np.random.default_rng(1).uniform(1e5, 1e6, size=int(400 / 0.02))
    cuts = providers.choose_pause_cuts(energies, 30.0)
    bounds = [0.0, *cuts, 400.0]
    assert all(0 < b - a <= 30.0 + 1e-6 for a, b in zip(bounds, bounds[1:]))
    assert all(b - a >= 30.0 - providers.CUT_SEARCH_SECONDS - 0.05 for a, b in zip(bounds, bounds[1:-1]))


def test_short_note_is_not_cut():
    assert providers.choose_pause_cuts(_speechy(29.9), 30.0) == []


def test_analysis_failure_falls_back_to_fixed_segments(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(providers, "_frame_energies", lambda source: None)

    def runner(cmd, **kwargs):
        calls.append(cmd)
        (tmp_path / "voice-000.mp3").write_bytes(b"x" * 4096)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    providers.normalize_audio_chunks(tmp_path / "in.m4a", tmp_path, chunk_seconds=30, runner=runner)
    assert "-segment_time" in calls[0] and "-segment_times" not in calls[0]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_real_audio_cut_avoids_tone_and_uses_the_gap(tmp_path):
    # 27 s tone, 0.8 s silence, 6 s tone: a fixed cut would land at 30 s inside the tone.
    source = tmp_path / "note.m4a"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=27",
         "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=0.8",
         "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=6",
         "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1", "-c:a", "aac", str(source)],
        check=True, capture_output=True,
    )
    out = tmp_path / "out"
    out.mkdir()
    chunks = providers.normalize_audio_chunks(source, out, chunk_seconds=30)
    assert len(chunks) == 2
    assert 26.9 <= providers._audio_duration(chunks[0]) <= 27.9
