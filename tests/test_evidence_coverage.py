"""Heat maps and the score chart must cover the whole video, not only its start."""

from __future__ import annotations

import numpy as np
import torch

from truthlens.cnnrnn.data import FRAMES
from truthlens.cnnrnn.evaluate import Platt
from truthlens.cnnrnn.model import TraceNet
from truthlens.cnnrnn.serve import score
from truthlens.services.trace_detection_service import (
    LIMITATIONS,
    frame_times,
    pick_frames,
)


def _attention(windows: int, best: int = 2) -> np.ndarray:
    a = np.full((windows, FRAMES), 0.1)
    a[:, best] = 0.3
    return a


def test_score_reports_every_window() -> None:
    torch.manual_seed(0)
    model = TraceNet(width=4, trace_width=4, hidden=8).eval()
    rng = np.random.default_rng(0)
    windows = rng.integers(0, 255, (3, FRAMES, 160, 160, 3), dtype=np.uint8)
    got = score(model, Platt(1.0, 0.0), windows)
    assert got.frame_probs.shape == got.attention.shape == (3, FRAMES)
    alone = score(model, Platt(1.0, 0.0), windows[2])
    assert np.allclose(got.frame_probs[2], alone.frame_probs[0])


def test_frame_times_follow_each_window() -> None:
    times = frame_times([0.0, 100.0])
    assert len(times) == 2 * FRAMES
    assert times[:2] == [0.0, 0.25] and times[FRAMES] == 100.0


def test_frames_come_from_the_windows_that_lean_hardest() -> None:
    probs = np.array([0.1, 0.2, 0.95, 0.3, 0.9, 0.15, 0.8, 0.05, 0.7, 0.4])
    times = frame_times([float(24 * i) for i in range(10)])
    ai = pick_frames(probs, _attention(10), times, toward_ai=True)
    assert ai == [(2, 2), (4, 2), (6, 2), (8, 2)]  # in time order
    real = pick_frames(probs, _attention(10), times, toward_ai=False)
    assert [w for w, _ in real] == [0, 1, 5, 7]


def test_one_window_still_gives_four_frames_without_repeats() -> None:
    got = pick_frames(np.array([0.9]), _attention(1), frame_times([0.0]), True)
    assert len(got) == 4 and len(set(got)) == 4 and (0, 2) in got


def test_overlapping_windows_never_show_the_same_moment_twice() -> None:
    times = frame_times([0.0, 0.0])
    got = pick_frames(np.array([0.9, 0.8]), _attention(2), times, True)
    shown = [times[w * FRAMES + t] for w, t in got]
    assert len(shown) == len(set(shown)) == 4


def test_limitations_describe_the_sampling_that_runs() -> None:
    assert "first 30 s" not in LIMITATIONS[0]
    assert "10" in LIMITATIONS[0]
