"""DetectionService: depends on protocols; one scoring path for API and batch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from truthlens.config import AppConfig
from truthlens.domain.interfaces import AnalysisBackend
from truthlens.domain.models import Verdict
from truthlens.errors import ModelUnavailable
from truthlens.explain.justification import (
    JustificationBuilder,
    StabilityResult,
    render_html,
)
from truthlens.explain.shap_explainer import ShapExplainer
from truthlens.modeling.store import ModelBundle


def verdict_for(p: float, low: float, high: float) -> Verdict:
    """Exact boundaries: below low is real, above high is AI, otherwise uncertain."""
    if p < low:
        return Verdict.LIKELY_REAL
    if p > high:
        return Verdict.LIKELY_AI
    return Verdict.UNCERTAIN


class Detector(Protocol):
    """What the API and the batch job need from any detection service."""

    @property
    def version(self) -> str: ...

    def score_video(self, path: Path) -> float: ...

    def analyze(self, path: Path, with_stability: bool = False) -> dict[str, Any]: ...


class DetectionService:
    def __init__(
        self, cfg: AppConfig, backend: AnalysisBackend, bundle: ModelBundle | None
    ) -> None:
        self._cfg, self._backend, self._bundle = cfg, backend, bundle
        self._explainer: ShapExplainer | None = None
        self._builder: JustificationBuilder | None = None
        if bundle is not None:
            self._explainer = ShapExplainer(bundle.estimator, bundle.train_x)
            self._builder = JustificationBuilder(
                bundle, self._explainer, (cfg.output.clip_min, cfg.output.clip_max)
            )

    @property
    def bundle(self) -> ModelBundle:
        if self._bundle is None:
            raise ModelUnavailable("No trained model is available yet.")
        return self._bundle

    @property
    def version(self) -> str:
        return self.bundle.version

    def score_video(self, path: Path) -> float:
        """Features for one video, then the calibrated, clipped probability."""
        return self.p_fake(self._backend.analyze(path, "features")["features"])

    def vector(self, features: dict[str, float]) -> NDArray[np.float64]:
        """Order features as the model expects; missing ones take the training median."""
        b = self.bundle
        med = np.median(b.train_x, axis=0)
        x = np.array([features.get(f, np.nan) for f in b.features], dtype=np.float64)
        return np.where(np.isfinite(x), x, med)

    def p_fake(self, features: dict[str, float]) -> float:
        """Calibrated and clipped probability. Used by the batch job."""
        b = self.bundle
        x = self.vector(features).reshape(1, -1)
        raw = b.estimator.predict_proba(x)[:, 1]
        p = float(b.calibrator.transform(raw)[0])
        return float(np.clip(p, self._cfg.output.clip_min, self._cfg.output.clip_max))

    def analyze(self, path: Path, with_stability: bool = False) -> dict[str, Any]:
        if self._builder is None:
            raise ModelUnavailable("No trained model is available yet.")
        out = self._backend.analyze(path, "detect")
        x = self.vector(out["features"])
        stability = self._stability(path, x) if with_stability else None
        report = self._builder.build(
            x,
            out["features"],
            out["meta"],
            out["frame_stats"],
            out["thumbs"],
            stability,
        )
        return {
            "p_fake": report.p_fake,
            "verdict": report.verdict,
            "confidence_band": [report.band_low, report.band_high],
            "justification": report.model_dump(),
            "report_html": render_html(report),
        }

    def _stability(self, path: Path, x: NDArray[np.float64]) -> StabilityResult:
        b = self.bundle
        base = self.p_fake_from_x(x)
        v0 = verdict_for(base, *b.thresholds)
        variants: list[dict[str, Any]] = []
        for v in self._backend.analyze(path, "stability")["variants"]:
            p = self.p_fake_from_x(self.vector(v["features"]))
            variants.append(
                {
                    "name": v["name"],
                    "p_fake": p,
                    "verdict": verdict_for(p, *b.thresholds).value,
                }
            )
        stable = all(v["verdict"] == v0.value for v in variants)
        note = (
            "The verdict held under mild crop, blur and recompression."
            if stable
            else "The verdict flipped under a mild change: treat it as unstable."
        )
        return StabilityResult(stable=stable, variants=variants, note=note)

    def p_fake_from_x(self, x: NDArray[np.float64]) -> float:
        feats = dict(zip(self.bundle.features, x.tolist(), strict=True))
        return self.p_fake(feats)
