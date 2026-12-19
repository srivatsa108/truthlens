from types import SimpleNamespace
from typing import Any

import numpy as np

from truthlens.cnn.detector import CnnScore
from truthlens.config import AppConfig
from truthlens.services.cnn_detection_service import CnnDetectionService


def _service() -> CnnDetectionService:
    manifest: dict[str, Any] = {
        "thresholds": {"low": 0.35, "high": 0.65},
        "model_name": "m",
        "metrics": {"nested_auc": {"point": 0.93, "ci95": [0.82, 0.99]}},
    }
    loaded: Any = SimpleNamespace(version="v0001", manifest=manifest)
    return CnnDetectionService(AppConfig(), None, loaded, None)  # type: ignore[arg-type]


def _score(p: float, outside: bool, spread: float = 0.1) -> CnnScore:
    probs = np.full(16, p)
    return CnnScore(p, (p - spread / 2, p + spread / 2), probs, 0.5, outside)


def _frames() -> np.ndarray:
    return np.zeros((16, 8, 8, 3), dtype=np.uint8)


def test_confident_verdicts_inside_the_training_distribution() -> None:
    svc = _service()
    assert svc._report(_score(0.9, False), _frames()).verdict == "likely AI"  # noqa: SLF001
    assert svc._report(_score(0.1, False), _frames()).verdict == "likely real"  # noqa: SLF001
    assert svc._report(_score(0.5, False), _frames()).verdict == "uncertain"  # noqa: SLF001


def test_unfamiliar_clip_is_never_confident() -> None:
    rep = _service()._report(_score(0.98, True), _frames())  # noqa: SLF001
    assert rep.verdict == "uncertain" and rep.reliability.outside_training
    assert len(rep.frame_scores) == 16 and len(rep.frames) == 4
    assert "estimate, not proof" in rep.disclaimer


def test_wide_spread_adds_a_warning() -> None:
    rep = _service()._report(_score(0.5, False, spread=0.6), _frames())  # noqa: SLF001
    assert rep.reliability.quality_warnings
