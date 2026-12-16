"""Frequency-domain features from single frames."""

from __future__ import annotations

import cv2
import numpy as np

from truthlens.domain.models import SampledVideo
from truthlens.features.base import BaseExtractor, gray, safe_mean, safe_std


class FrequencyExtractor(BaseExtractor):
    name = "frequency"
    version = "1"
    description = (
        "How much energy sits in high spatial frequencies, and the spectrum slope."
    )
    formula_summary = (
        "2-D FFT power; high-frequency share beyond 0.35 of Nyquist; slope of "
        "log radial power versus log radius; share of DCT energy in high bands."
    )
    units = "ratio / slope"
    direction_hint = "Generators often leave a spectrum that falls off differently."
    failure_cases = (
        "Heavy compression and resizing reshape the spectrum of real video too."
    )
    evidence_template = "Spectral {feature} is {value:.3g}."

    def extract(self, video: SampledVideo) -> dict[str, float]:
        hf: list[float] = []
        slope: list[float] = []
        mid: list[float] = []
        dct_hf: list[float] = []
        for frame in video.spatial:
            g = gray(frame)
            g = g - g.mean()
            win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
            power = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
            h, w = power.shape
            yy, xx = np.indices(power.shape)
            r = np.hypot((yy - h / 2) / (h / 2), (xx - w / 2) / (w / 2))
            total = power.sum() + 1e-9
            hf.append(float(power[r > 0.35].sum() / total))
            mid.append(float(power[(r > 0.15) & (r <= 0.35)].sum() / total))
            bins = np.linspace(0.02, 1.0, 24)
            idx = np.digitize(r.ravel(), bins)
            sums = np.bincount(idx, weights=power.ravel(), minlength=len(bins) + 1)
            cnts = np.bincount(idx, minlength=len(bins) + 1)
            prof = sums[1:-1] / np.maximum(cnts[1:-1], 1)
            ok = prof > 0
            if ok.sum() > 4:
                x = np.log(bins[:-1][ok])
                y = np.log(prof[ok])
                slope.append(float(np.polyfit(x, y, 1)[0]))
            crop = g[: g.shape[0] // 8 * 8, : g.shape[1] // 8 * 8]
            d = cv2.dct(crop.astype(np.float32))
            e = d**2
            hh, ww = e.shape
            yi, xi = np.indices(e.shape)
            high = (yi / hh + xi / ww) > 0.5
            dct_hf.append(float(e[high].sum() / (e.sum() + 1e-9)))
        return {
            "fft_hf_ratio": safe_mean(hf),
            "fft_hf_ratio_std": safe_std(hf),
            "fft_mid_ratio": safe_mean(mid),
            "radial_slope": safe_mean(slope),
            "radial_slope_std": safe_std(slope),
            "dct_hf_ratio": safe_mean(dct_hf),
        }
