"""Format-confound checks used to hold back a 'likely AI' verdict on reel-like clips."""

from __future__ import annotations

import numpy as np

from truthlens.cnn.confounds import frame_shortcut_warnings, has_format_confound


def _stack(value: int, n: int = 8, size: int = 160) -> np.ndarray:
    rng = np.random.default_rng(0)
    base = np.full((n, size, size, 3), value, dtype=np.int16)
    base += rng.integers(-20, 20, size=base.shape, dtype=np.int16)
    return np.clip(base, 0, 255).astype(np.uint8)


def test_dark_clip_is_confounded() -> None:
    frames = np.zeros((8, 160, 160, 3), dtype=np.uint8)
    assert has_format_confound(frames)
    assert any("dark" in w.lower() for w in frame_shortcut_warnings(frames))


def test_bright_plain_clip_is_not_confounded() -> None:
    frames = _stack(150)
    assert not has_format_confound(frames)


def test_burned_in_captions_are_confounded() -> None:
    frames = _stack(150)
    h = frames.shape[1]
    for x in range(30, 130, 4):  # sharp vertical strokes in the caption band
        frames[:, int(h * 0.6) : int(h * 0.85), x : x + 2, :] = 255
        frames[:, int(h * 0.6) : int(h * 0.85), x + 2 : x + 4, :] = 0
    assert has_format_confound(frames)
