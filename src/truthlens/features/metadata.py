"""Container metadata. Off by default: only used in the ablation and baseline."""

from __future__ import annotations

import math

from truthlens.domain.models import SampledVideo
from truthlens.features.base import BaseExtractor


class MetadataExtractor(BaseExtractor):
    name = "metadata"
    version = "1"
    description = "File and stream metadata (bitrate, size, fps, duration, resolution)."
    formula_summary = "log bitrate, log size, fps, duration, width, height."
    units = "mixed"
    direction_hint = "Often a shortcut: scraped sources differ in encoder settings."
    failure_cases = "Does not describe content; any re-encode destroys it."
    evidence_template = "Metadata {feature} is {value:.3g}."

    def extract(self, video: SampledVideo) -> dict[str, float]:
        m = video.meta
        if m is None:
            return {}
        return {
            "log_bitrate": math.log(max(m.bitrate, 1.0)),
            "log_size": math.log(max(m.size_bytes, 1)),
            "fps": m.fps,
            "duration_s": m.duration_s,
            "width": float(m.width),
            "height": float(m.height),
        }
