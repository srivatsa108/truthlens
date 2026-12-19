"""Aspect-preserving frame crops: top and bottom squares of a portrait frame."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from truthlens.errors import DecodeError

Crops = NDArray[np.uint8]  # (n_frames, 2, size, size, 3), RGB


def read_square_crops(path: Path, n: int, size: int) -> Crops:
    """`n` evenly spaced frames, each as two square crops (no distortion)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise DecodeError("The video could not be opened.")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < n:
            raise DecodeError("The video has too few frames.")
        wanted = {int(i) for i in np.linspace(0, total - 1, n)}
        out: list[Crops] = []
        for i in range(max(wanted) + 1):
            if not cap.grab():
                break
            if i not in wanted:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            s = min(h, w)
            parts = (
                (frame[:s], frame[h - s :])
                if h >= w
                else (frame[:, :s], frame[:, w - s :])
            )
            out.append(
                np.stack(
                    [
                        cv2.cvtColor(
                            cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2RGB,
                        )
                        for p in parts
                    ]
                )
            )
    finally:
        cap.release()
    if len(out) < max(2, n // 2):
        raise DecodeError("Too few frames could be decoded.")
    while len(out) < n:
        out.append(out[-1])
    return np.stack(out[:n]).astype(np.uint8)
