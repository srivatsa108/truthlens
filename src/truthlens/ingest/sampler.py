"""Frame sampling: evenly spaced single frames and windows of consecutive frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from truthlens.config import Ingest
from truthlens.domain.models import Frame, SampledVideo
from truthlens.errors import DecodeError


def plan_indices(n_frames: int, ing: Ingest) -> tuple[list[int], list[list[int]]]:
    """Deterministic indices. Temporal windows never mix evenly spaced frames."""
    n_spatial = min(ing.spatial_frames, n_frames)
    spatial = sorted({int(i) for i in np.linspace(0, n_frames - 1, n_spatial)})
    wl = min(ing.window_len, n_frames)
    last_start = max(n_frames - wl, 0)
    starts = sorted({int(s) for s in np.linspace(0, last_start, ing.windows)})
    windows = [list(range(s, s + wl)) for s in starts]
    return spatial, windows


class WindowSampler:
    """Reads only the frames we need, in one sequential pass."""

    def __init__(self, ing: Ingest) -> None:
        self._ing = ing

    def sample(self, path: Path, n_frames: int) -> SampledVideo:
        spatial_idx, window_idx = plan_indices(n_frames, self._ing)
        wanted = set(spatial_idx) | {i for w in window_idx for i in w}
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise DecodeError("The video could not be opened.")
        got: dict[int, Frame] = {}
        try:
            last = max(wanted)
            for i in range(last + 1):
                if not cap.grab():
                    break
                if i in wanted:
                    ok, frame = cap.retrieve()
                    if ok:
                        got[i] = frame
        finally:
            cap.release()
        spatial = [got[i] for i in spatial_idx if i in got]
        windows = [[got[i] for i in w if i in got] for w in window_idx]
        windows = [w for w in windows if len(w) >= 2]
        if len(spatial) < 2 or not windows:
            raise DecodeError("Too few frames could be decoded.")
        return SampledVideo(spatial=spatial, windows=windows)
