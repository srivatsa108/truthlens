"""Compression traces: block boundaries and quantisation."""

from __future__ import annotations

import cv2
import numpy as np

from truthlens.domain.models import SampledVideo
from truthlens.features.base import BaseExtractor, gray, safe_mean


class CompressionExtractor(BaseExtractor):
    name = "compression"
    version = "1"
    description = (
        "Block-edge strength and how sparse the quantised DCT coefficients are."
    )
    formula_summary = (
        "mean |step| across 8-pixel boundaries divided by elsewhere; share of "
        "near-zero 8x8 DCT coefficients."
    )
    units = "ratio / share"
    direction_hint = "Different encoders and double compression leave different traces."
    failure_cases = "Resizing to the working size weakens block traces for every video."
    evidence_template = "Compression {feature} is {value:.3g}."

    def extract(self, video: SampledVideo) -> dict[str, float]:
        block, zero, dc_ratio = [], [], []
        for f in video.spatial:
            g = gray(f)
            h, w = (s // 8 * 8 for s in g.shape)
            g = g[:h, :w]
            dx = np.abs(np.diff(g, axis=1))
            cols = np.arange(dx.shape[1])
            on = dx[:, cols % 8 == 7].mean()
            off = dx[:, cols % 8 != 7].mean()
            block.append(float(on / (off + 1e-6)))
            tiles = g.reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)
            step = max(1, len(tiles) // 400)
            coefs = np.stack([cv2.dct(t) for t in tiles[::step]])
            ac = np.abs(coefs).reshape(len(coefs), -1)[:, 1:]
            zero.append(float((ac < 0.5).mean()))
            dc_ratio.append(float(np.abs(coefs[:, 0, 0]).mean() / (ac.mean() + 1e-6)))
        return {
            "blockiness": safe_mean(block),
            "dct_zero_share": safe_mean(zero),
            "dc_to_ac_ratio": safe_mean(dc_ratio),
        }
