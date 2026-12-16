"""Noise, sharpness and texture features from single frames."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import stats

from truthlens.domain.models import SampledVideo
from truthlens.features.base import BaseExtractor, gray, safe_mean, safe_std


def lbp_codes(g: np.ndarray) -> np.ndarray:
    """8-neighbour local binary pattern codes for the interior of a grey image."""
    c = g[1:-1, 1:-1]
    nbrs = [
        g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:],
        g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2],
    ]  # fmt: skip
    code = np.zeros(c.shape, dtype=np.uint8)
    for bit, n in enumerate(nbrs):
        code |= ((n >= c).astype(np.uint8) << bit).astype(np.uint8)
    return code


def _transitions(code: int) -> int:
    bits = [(code >> i) & 1 for i in range(8)]
    return sum(bits[i] != bits[(i + 1) % 8] for i in range(8))


_UNIFORM = np.array([_transitions(c) <= 2 for c in range(256)])


class NoiseExtractor(BaseExtractor):
    name = "noise"
    version = "1"
    description = "Sharpness, sensor-like noise residual and micro-texture statistics."
    formula_summary = (
        "log Laplacian variance; residual = frame minus Gaussian blur (std, kurtosis, "
        "lag-1 autocorrelation); LBP entropy and uniform-pattern share."
    )
    units = "grey levels / entropy bits"
    direction_hint = (
        "Real cameras leave structured sensor noise; generators are often cleaner."
    )
    failure_cases = (
        "Denoised or stabilised real video looks synthetic; noisy fakes look real."
    )
    evidence_template = "Texture {feature} is {value:.3g}."

    def extract(self, video: SampledVideo) -> dict[str, float]:
        lap, res_std, res_kurt, res_ac, ent, uni, edge = ([] for _ in range(7))
        for frame in video.spatial:
            g = gray(frame)
            lap.append(float(np.log(cv2.Laplacian(g, cv2.CV_32F).var() + 1e-6)))
            resid = g - cv2.GaussianBlur(g, (0, 0), 1.2)
            res_std.append(float(resid.std()))
            res_kurt.append(float(stats.kurtosis(resid.ravel())))
            a = resid[:, :-1].ravel()
            b = resid[:, 1:].ravel()
            res_ac.append(float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 else 0.0)
            codes = lbp_codes(g)
            hist = np.bincount(codes.ravel(), minlength=256).astype(np.float64)
            p = hist / hist.sum()
            nz = p[p > 0]
            ent.append(float(-(nz * np.log2(nz)).sum()))
            uni.append(float(p[_UNIFORM].sum()))
            sob = cv2.Sobel(g, cv2.CV_32F, 1, 1)
            edge.append(float(np.percentile(np.abs(sob), 99)))
        return {
            "lap_logvar": safe_mean(lap),
            "lap_logvar_std": safe_std(lap),
            "resid_std": safe_mean(res_std),
            "resid_kurtosis": safe_mean(res_kurt),
            "resid_autocorr": safe_mean(res_ac),
            "lbp_entropy": safe_mean(ent),
            "lbp_uniform_share": safe_mean(uni),
            "edge_p99": safe_mean(edge),
        }
