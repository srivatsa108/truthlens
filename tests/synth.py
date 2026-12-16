"""Synthetic videos with a known answer. Tests never touch the private data."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_video(
    path: Path,
    kind: str,  # "real" (sensor-like noise, jittery motion) or "fake" (clean, smooth)
    seed: int,
    size: tuple[int, int] = (180, 320),
    n_frames: int = 40,
    static: bool = False,
    noise: float | None = None,
    blur: float | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    w, h = size
    field = cv2.resize(
        rng.uniform(40, 215, (8, 6, 3)).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    detail = cv2.resize(
        rng.normal(0, 14, (h // 6, w // 6, 3)).astype(np.float32), (w, h)
    )
    base = np.clip(field + detail, 0, 255)
    vx, vy = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
    sigma = (
        noise if noise is not None else (rng.uniform(5, 9) if kind == "real" else 0.0)
    )
    blur_s = (
        blur if blur is not None else (0.0 if kind == "real" else rng.uniform(1.0, 1.6))
    )
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for t in range(n_frames):
        jit = rng.normal(0, 1.5, 2) if kind == "real" else np.zeros(2)
        dx, dy = (0.0, 0.0) if static else (t * vx + jit[0], t * vy + jit[1])
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(base, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        if blur_s > 0:
            frame = cv2.GaussianBlur(frame, (0, 0), blur_s)
        if sigma > 0:
            frame = frame + rng.normal(0, sigma, frame.shape)
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))
    writer.release()
    return path


def make_dataset(root: Path, n_per_class: int = 12, size_variants: int = 3) -> None:
    """data/original_videos (real, label 0) and data/fake_reels (AI, label 1)."""
    sizes = [(180, 320), (162, 288), (198, 352)][:size_variants]
    for kind, folder in (("real", "original_videos"), ("fake", "fake_reels")):
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            make_video(d / f"{kind}_{i:02d}.mp4", kind, seed=1000 * (kind == "fake") + i,
                       size=sizes[i % len(sizes)])  # fmt: skip
