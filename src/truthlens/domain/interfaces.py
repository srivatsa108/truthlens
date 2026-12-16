"""Small Protocols (Interface Segregation). Concrete classes are wired in bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from truthlens.domain.models import SampledVideo


class FeatureExtractor(Protocol):
    name: str
    version: str
    description: str
    direction_hint: str

    def params(self) -> dict[str, Any]: ...

    def extract(self, video: SampledVideo) -> dict[str, float]: ...


class Classifier(Protocol):
    def fit(self, x: NDArray[np.float64], y: NDArray[np.int_]) -> Any: ...

    def predict_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...


class Explainer(Protocol):
    def explain(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def base_value(self) -> float: ...


class ModelStore(Protocol):
    def save(self, bundle: Any, manifest: dict[str, Any]) -> str: ...

    def load_current(self) -> Any: ...


class AnalysisBackend(Protocol):
    """Decodes untrusted video. Only implementations run ffmpeg or OpenCV decode."""

    def analyze(self, path: Path, mode: str = "features") -> dict[str, Any]: ...


@dataclass(frozen=True)
class LabeledVideo:
    path: Path
    name: str  # name exactly as found on disk (or in the CSV)
    label: int  # 1 = AI (positive class), 0 = real


@dataclass(frozen=True)
class LabelIssues:
    missing_files: list[str]
    unlisted_files: list[str]


class LabelSource(Protocol):
    def labeled(self) -> Sequence[LabeledVideo]: ...

    def issues(self) -> LabelIssues: ...
