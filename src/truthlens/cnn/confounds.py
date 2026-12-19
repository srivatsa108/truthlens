"""Format confounds in the training data (dark background, burned-in captions, soft frames).

Pure numpy and OpenCV, so it can be used and tested without torch. Aggregates only.
"""

from __future__ import annotations

import cv2
import numpy as np

from truthlens.cnn.frames import FrameStack

DARK_LIMIT = 0.25
CAPTION_LIMIT = 0.045
SOFT_LIMIT = 35.0


def frame_confounds(frames: FrameStack) -> tuple[float, float, float]:
    """(dark share, caption edge density, median sharpness): known training-data confounds."""
    g = frames.astype(np.float32).mean(axis=-1)
    h, w = g.shape[1], g.shape[2]
    dark_share = float((g < 25.0).mean())
    y0, y1 = int(h * 0.56), int(h * 0.88)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    band = g[:, y0:y1, x0:x1]
    caption_edges = float((np.abs(np.diff(band, axis=2)) > 40.0).mean())
    blur_vars = [float(cv2.Laplacian(f, cv2.CV_32F).var()) for f in g]
    return dark_share, caption_edges, float(np.median(blur_vars))


def has_format_confound(frames: FrameStack) -> bool:
    """True for a dark and/or captioned clip. Used for a warning only, never to change a verdict."""
    dark_share, caption_edges, _ = frame_confounds(frames)
    return dark_share > DARK_LIMIT or caption_edges > CAPTION_LIMIT


def frame_shortcut_warnings(frames: FrameStack) -> list[str]:
    """Flag known training-data confounds on a clip (aggregates only)."""
    dark_share, caption_edges, med_sharp = frame_confounds(frames)
    warnings: list[str] = []
    if caption_edges > CAPTION_LIMIT:
        warnings.append(
            f"High sharp-edge density in the lower caption zone ({caption_edges:.3f}); "
            "burned-in subtitles can bias the score toward AI."
        )
    if dark_share > DARK_LIMIT:
        warnings.append(
            f"Very dark background ({dark_share:.0%} near-black pixels); "
            "dark clips are rarer among the real training videos."
        )
    if med_sharp < SOFT_LIMIT:
        warnings.append(
            f"Soft or blurry frames (median Laplacian var {med_sharp:.1f}); "
            "heavy blur collapses fine visual detection cues."
        )
    return warnings
