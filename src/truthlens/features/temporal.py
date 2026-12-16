"""Temporal features, computed only inside windows of consecutive frames."""

from __future__ import annotations

import cv2
import numpy as np

from truthlens.domain.models import SampledVideo
from truthlens.features.base import BaseExtractor, gray, safe_mean, safe_std


class TemporalExtractor(BaseExtractor):
    name = "temporal"
    version = "1"
    description = (
        "Frame-to-frame change, optical-flow smoothness and brightness flicker."
    )
    formula_summary = (
        "mean |I(t+1)-I(t)|; Farneback flow magnitude and its change over time; "
        "std of per-frame mean luminance."
    )
    units = "grey levels / pixels per frame"
    direction_hint = "AI video is often too smooth or has unnatural motion jitter."
    failure_cases = "Static scenes, cuts and camera shake distort every temporal cue."
    evidence_template = "Frame-to-frame {feature} is {value:.3g}."

    def extract(self, video: SampledVideo) -> dict[str, float]:
        diffs: list[float] = []
        diff_cv: list[float] = []
        flow_mag: list[float] = []
        flow_smooth: list[float] = []
        flow_dir: list[float] = []
        flicker: list[float] = []
        lum_jump: list[float] = []
        for window in video.windows:
            g = [gray(f) for f in window]
            small = [cv2.resize(x, (180, 320), interpolation=cv2.INTER_AREA) for x in g]
            d = [float(np.abs(g[i + 1] - g[i]).mean()) for i in range(len(g) - 1)]
            diffs.append(safe_mean(d))
            diff_cv.append(safe_std(d) / (safe_mean(d) + 1e-6))
            lum = [float(x.mean()) for x in g]
            flicker.append(safe_std(lum))
            lum_jump.append(safe_mean(np.abs(np.diff(lum))))
            mags: list[float] = []
            for i in range(len(small) - 1):
                flow = cv2.calcOpticalFlowFarneback(
                    small[i].astype(np.uint8),
                    small[i + 1].astype(np.uint8),
                    None, 0.5, 2, 15, 2, 5, 1.1, 0,
                )  # fmt: skip
                mag = np.hypot(flow[..., 0], flow[..., 1])
                mags.append(float(mag.mean()))
                ang = np.arctan2(flow[..., 1], flow[..., 0])
                flow_dir.append(float(np.abs(np.mean(np.exp(1j * ang)))))
                # local spatial smoothness: how much neighbouring flow vectors differ
                gx = np.abs(np.diff(flow, axis=1)).mean()
                gy = np.abs(np.diff(flow, axis=0)).mean()
                flow_smooth.append(float((gx + gy) / 2))
            flow_mag.extend(mags)
        return {
            "diff_mean": safe_mean(diffs),
            "diff_cv": safe_mean(diff_cv),
            "flow_mag_mean": safe_mean(flow_mag),
            "flow_mag_std": safe_std(flow_mag),
            "flow_spatial_grad": safe_mean(flow_smooth),
            "flow_dir_coherence": safe_mean(flow_dir),
            "lum_flicker": safe_mean(flicker),
            "lum_jump": safe_mean(lum_jump),
        }
