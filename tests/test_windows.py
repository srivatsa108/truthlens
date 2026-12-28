"""Speed variation in training, and several windows per uploaded video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tests.synth import make_video
from truthlens.cnnrnn.data import CACHED, FRAMES, read_video, read_windows, window
from truthlens.cnnrnn.evaluate import Platt
from truthlens.cnnrnn.model import TraceNet
from truthlens.cnnrnn.serve import score
from truthlens.cnnrnn.train import to_batch


def _stack(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.uint8)[:, None, None, None] * np.ones(
        (1, 160, 160, 3), np.uint8
    )


def _picked(s: np.ndarray) -> list[int]:
    return [int(f[0, 0, 0]) for f in s]


def test_window_stride_changes_the_apparent_speed() -> None:
    s = _stack(CACHED)
    assert _picked(window(s, 1)) == list(range(8))
    assert _picked(window(s, 2)) == list(range(0, 16, 2))
    assert _picked(window(s, 3, start=2)) == list(range(2, 24, 3))


def test_window_never_runs_off_a_short_clip() -> None:
    assert _picked(window(_stack(12), 3)) == list(range(8))  # stride falls back to 1
    short = _picked(window(_stack(5), 2))
    assert len(short) == FRAMES and short[0] == 0 and short[-1] == 4


def test_training_batches_vary_speed_and_evaluation_does_not() -> None:
    s = [_stack(CACHED)]
    plain = to_batch(s, None)
    assert plain.shape == (1, FRAMES, 3, 128, 128)
    rng = np.random.default_rng(0)
    steps = set()
    for _ in range(60):
        x = to_batch(s, rng)[0, :, 0, 64, 64]
        steps.add(round(float((x[-1] - x[0]).abs()) * 255, -1))
    assert len(steps) >= 3  # slow, normal and fast clips all appear


def test_long_videos_give_three_windows_and_short_ones_one(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    make_video(video, "real", seed=1, n_frames=240)
    stack, starts = read_windows(video, tmp_path / "n.mp4")
    assert stack.shape == (3, FRAMES, 160, 160, 3)
    assert starts[0] == 0.0 and starts[-1] > 5
    make_video(video, "real", seed=1, n_frames=60)
    assert read_windows(video, tmp_path / "n.mp4")[0].shape[0] == 1
    assert len(read_video(video, tmp_path / "n.mp4")) == 16  # 2 s at 8 fps


def test_score_combines_windows() -> None:
    torch.manual_seed(0)
    model = TraceNet(width=4, trace_width=4, hidden=8).eval()
    rng = np.random.default_rng(0)
    windows = rng.integers(0, 255, (3, FRAMES, 160, 160, 3), dtype=np.uint8)
    got = score(model, Platt(1.0, 0.0), windows)
    assert len(got.window_probs) == 3
    assert got.band[0] <= got.p_fake <= got.band[1]
    one = score(model, Platt(1.0, 0.0), windows[0])
    assert np.isclose(one.p_fake, got.window_probs[0])
