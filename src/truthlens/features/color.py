"""Colour and brightness statistics."""

from __future__ import annotations

import cv2
import numpy as np

from truthlens.domain.models import SampledVideo
from truthlens.features.base import BaseExtractor, safe_mean, safe_std


def _entropy(channel: np.ndarray) -> float:
    hist = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


class ColorExtractor(BaseExtractor):
    name = "color"
    version = "1"
    description = "Saturation, brightness and colour-histogram statistics."
    formula_summary = (
        "HSV saturation mean/std; value std; colourfulness (Hasler-Suesstrunk); "
        "per-channel histogram entropy; clipped-pixel share; brightness drift."
    )
    units = "0-255 or bits"
    direction_hint = (
        "Generated footage can be over-saturated or have unusual tone range."
    )
    failure_cases = "Filters and grading on real video produce the same cues."
    evidence_template = "Colour {feature} is {value:.3g}."

    def extract(self, video: SampledVideo) -> dict[str, float]:
        sat_m, sat_s, val_s, colorful, ent, clip = ([] for _ in range(6))
        means: list[float] = []
        for f in video.spatial:
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            sat_m.append(float(hsv[..., 1].mean()))
            sat_s.append(float(hsv[..., 1].std()))
            val_s.append(float(hsv[..., 2].std()))
            b, g, r = (f[..., i].astype(np.float32) for i in range(3))
            rg, yb = r - g, 0.5 * (r + g) - b
            colorful.append(
                float(
                    np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
                )
            )
            ent.append(safe_mean([_entropy(f[..., i]) for i in range(3)]))
            gr = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            clip.append(float(((gr <= 3) | (gr >= 252)).mean()))
            means.append(float(gr.mean()))
        return {
            "sat_mean": safe_mean(sat_m),
            "sat_std": safe_mean(sat_s),
            "val_std": safe_mean(val_s),
            "colorfulness": safe_mean(colorful),
            "hist_entropy": safe_mean(ent),
            "clipped_share": safe_mean(clip),
            "brightness_drift": safe_std(means),
        }
