"""Leakage-safe preprocessing: crop bars and border overlays, one working size."""

from __future__ import annotations

import cv2
import numpy as np

from truthlens.config import Ingest
from truthlens.domain.models import Frame, SampledVideo


def detect_letterbox(
    frames: list[Frame], dark_level: float
) -> tuple[int, int, int, int]:
    """Return (top, bottom, left, right) bar sizes found on every given frame."""
    h, w = frames[0].shape[:2]
    gray = np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames], axis=0)
    rows = gray.mean(axis=1)
    cols = gray.mean(axis=0)
    max_h, max_w = h // 3, w // 3

    def run(profile: np.ndarray, limit: int) -> int:
        n = 0
        while n < limit and profile[n] < dark_level:
            n += 1
        return n

    return (
        run(rows, max_h),
        run(rows[::-1], max_h),
        run(cols, max_w),
        run(cols[::-1], max_w),
    )


CORNER_W, CORNER_H = 0.22, 0.12  # corner box size as a share of the frame


def corner_boxes(h: int, w: int) -> list[tuple[int, int, int, int]]:
    """(y0, y1, x0, x1) for the four corners."""
    ch, cw = int(h * CORNER_H), int(w * CORNER_W)
    return [
        (0, ch, 0, cw),
        (0, ch, w - cw, w),
        (h - ch, h, 0, cw),
        (h - ch, h, w - cw, w),
    ]


def detect_static_overlays(windows: list[list[Frame]]) -> np.ndarray | None:
    """Mask of corner boxes that never change while the rest of the frame moves.

    A fixed logo or platform overlay is static even when the scene is not. Noise is
    suppressed by blurring first so sensor noise does not look like motion.
    """
    diffs: list[np.ndarray] = []
    for win in windows:
        small = [
            cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(
                np.float32
            )
            for f in win
        ]
        diffs += [np.abs(small[i + 1] - small[i]) for i in range(len(small) - 1)]
    if not diffs:
        return None
    motion = np.mean(diffs, axis=0)
    h, w = motion.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    boxes = corner_boxes(h, w)
    inside = np.zeros((h, w), dtype=bool)
    for y0, y1, x0, x1 in boxes:
        inside[y0:y1, x0:x1] = True
    rest = float(motion[~inside].mean())
    if rest <= 0.8:  # a still scene: a static corner proves nothing
        return None
    still = (motion < 0.35 * rest).astype(np.uint8)
    found = False
    for y0, y1, x0, x1 in boxes:
        part = still[y0:y1, x0:x1]
        if part.mean() >= 0.4:  # a large still patch in a moving scene: an overlay
            mask[y0:y1, x0:x1] = part * 255
            found = True
    if not found:
        return None
    dilated: np.ndarray = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    return dilated


class Preprocessor:
    def __init__(self, ing: Ingest) -> None:
        self._ing = ing

    def _crop_box(self, frames: list[Frame]) -> tuple[int, int, int, int]:
        h, w = frames[0].shape[:2]
        t, b, left, r = detect_letterbox(frames, self._ing.letterbox_dark_level)
        top, bottom, lft, rgt = t, h - b, left, w - r
        mh = int((bottom - top) * self._ing.edge_margin_frac)
        mw = int((rgt - lft) * self._ing.edge_margin_frac)
        top, bottom, lft, rgt = top + mh, bottom - mh, lft + mw, rgt - mw
        return top, bottom, lft, rgt

    def _fit(self, frame: Frame, box: tuple[int, int, int, int]) -> Frame:
        top, bottom, lft, rgt = box
        crop = frame[top:bottom, lft:rgt]
        tw, th = self._ing.work_width, self._ing.work_height
        ch, cw = crop.shape[:2]
        target_ratio = tw / th
        if cw / ch > target_ratio:  # too wide: trim the sides, keep aspect
            new_w = int(ch * target_ratio)
            x0 = (cw - new_w) // 2
            crop = crop[:, x0 : x0 + new_w]
        else:
            new_h = int(cw / target_ratio)
            y0 = (ch - new_h) // 2
            crop = crop[y0 : y0 + new_h]
        resized: Frame = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        return resized

    def apply(self, video: SampledVideo) -> SampledVideo:
        everything = video.spatial + [f for w in video.windows for f in w]
        box = self._crop_box(everything)
        spatial = [self._fit(f, box) for f in video.spatial]
        windows = [[self._fit(f, box) for f in w] for w in video.windows]
        mask = detect_static_overlays(windows)
        if mask is not None:
            spatial = [cv2.inpaint(f, mask, 3, cv2.INPAINT_TELEA) for f in spatial]
            windows = [
                [cv2.inpaint(f, mask, 3, cv2.INPAINT_TELEA) for f in w] for w in windows
            ]
        return SampledVideo(spatial=spatial, windows=windows, meta=video.meta)
