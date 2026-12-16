"""Pick 3 to 4 representative frames from per-frame statistics, with a reason."""

from __future__ import annotations

from typing import Any

import numpy as np

_STAT_FOR_FAMILY = {
    "noise": ("noise", "strongest noise residual"),
    "frequency": ("sharpness", "most extreme sharpness"),
    "compression": ("sharpness", "most extreme sharpness"),
    "color": ("brightness", "most extreme brightness"),
    "temporal": ("brightness", "largest brightness change in the clip"),
    "metadata": ("sharpness", "most extreme sharpness"),
}


def pick_frames(
    frame_stats: list[dict[str, float]], top_feature: str, thumbs: list[str], n: int = 4
) -> list[dict[str, Any]]:
    """Frames where the signal behind the top evidence feature is most extreme."""
    if not frame_stats:
        return []
    family = top_feature.split(".", 1)[0]
    stat, reason = _STAT_FOR_FAMILY.get(family, ("sharpness", "most extreme sharpness"))
    vals = np.array([s[stat] for s in frame_stats], dtype=float)
    dev = np.abs(vals - np.median(vals))
    order = [int(i) for i in np.argsort(-dev)]
    chosen: list[int] = []
    for i in order:  # skip near-adjacent frames so the picks differ
        if all(abs(i - j) > 1 for j in chosen):
            chosen.append(i)
        if len(chosen) == n:
            break
    chosen.sort()
    return [
        {
            "index": i,
            "reason": f"Frame {i + 1} of {len(frame_stats)}: {reason}",
            "thumb": thumbs[i],
        }
        for i in chosen
        if i < len(thumbs)
    ]
