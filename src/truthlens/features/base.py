"""Shared helpers for extractors. Each extractor documents itself."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from truthlens.domain.models import Frame


def gray(frame: Frame) -> NDArray[np.float32]:
    out: NDArray[np.float32] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(
        np.float32
    )
    return out


def safe_mean(values: list[float] | NDArray[np.float64]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else 0.0


def safe_std(values: list[float] | NDArray[np.float64]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.std()) if arr.size > 1 else 0.0


@dataclass
class ExtractorInfo:
    """Documentation metadata used by the feature catalogue."""

    name: str
    description: str
    formula_summary: str
    units: str
    direction_hint: str
    failure_cases: str
    evidence_template: str


class BaseExtractor:
    """Convenience base: subclasses set metadata and implement `extract`."""

    name = "base"
    version = "1"
    description = ""
    formula_summary = ""
    units = "unitless"
    direction_hint = ""
    failure_cases = ""
    evidence_template = "{feature} is {value:.3g}."

    def params(self) -> dict[str, Any]:
        return {}

    def info(self) -> ExtractorInfo:
        return ExtractorInfo(
            self.name,
            self.description,
            self.formula_summary,
            self.units,
            self.direction_hint,
            self.failure_cases,
            self.evidence_template,
        )
