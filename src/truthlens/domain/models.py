"""Frozen dataclasses passed between layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

Frame = NDArray[np.uint8]


class Verdict(StrEnum):
    LIKELY_REAL = "likely real"
    UNCERTAIN = "uncertain"
    LIKELY_AI = "likely AI"


@dataclass(frozen=True)
class VideoMeta:
    duration_s: float
    width: int
    height: int
    fps: float
    n_frames: int
    codec: str
    bitrate: float
    size_bytes: int
    n_video_streams: int = 1
    n_audio_streams: int = 0


@dataclass(frozen=True)
class SampledVideo:
    """Frames drawn by the sampler: single frames and windows of consecutive ones."""

    spatial: list[Frame]
    windows: list[list[Frame]]
    meta: VideoMeta | None = None


@dataclass(frozen=True)
class FeatureVector:
    values: dict[str, float]

    def names(self) -> list[str]:
        return sorted(self.values)


@dataclass(frozen=True)
class Evidence:
    feature: str
    sentence: str
    value: float
    shap: float
    percentile_real: float
    percentile_fake: float
    towards: str


@dataclass(frozen=True)
class Prediction:
    p_fake: float
    verdict: Verdict
    band: tuple[float, float]
    evidence: list[Evidence] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
