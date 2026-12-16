"""SHAP on the fitted model itself (never on a calibration wrapper)."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(1.0 / (1.0 + np.exp(-z)))


class ShapExplainer:
    """Contributions are in the model's raw output units.

    Random Forest and decision tree: raw output = P(AI) from the forest.
    Gradient boosting and logistic regression: raw output = log-odds.
    `to_probability` maps raw output to an uncalibrated probability monotonically;
    the calibrator then maps that to the shown p_fake (also monotonic), so the
    ranking of evidence is preserved.
    """

    def __init__(self, model: Any, background: NDArray[np.float64]) -> None:
        self._model = model
        self._linear = isinstance(model, Pipeline)
        if self._linear:
            self._pre = model[:-1]
            clf = model[-1]
            self._explainer = shap.LinearExplainer(clf, self._pre.transform(background))
            self._logit = True
        else:
            self._explainer = shap.TreeExplainer(model)
            self._logit = type(model).__name__ == "GradientBoostingClassifier"

    def _x(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self._pre.transform(x)) if self._linear else x

    def contributions(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        vals = self._explainer.shap_values(self._x(x))
        arr = np.asarray(vals[1] if isinstance(vals, list) else vals)
        if arr.ndim == 3:  # (n, features, classes)
            arr = arr[..., 1]
        return np.asarray(arr, dtype=np.float64)

    def base_value(self) -> float:
        ev = np.atleast_1d(np.asarray(self._explainer.expected_value, dtype=np.float64))
        return float(ev[-1] if ev.size > 1 else ev[0])

    def raw_output(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._logit:
            return np.asarray(self._model.decision_function(x), dtype=np.float64)
        return np.asarray(self._model.predict_proba(x)[:, 1], dtype=np.float64)

    def to_probability(self, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        return _sigmoid(raw) if self._logit else np.asarray(raw, dtype=np.float64)

    def additivity_gap(self, x: NDArray[np.float64]) -> float:
        """Max |base + sum(contrib) - raw output|: must be ~0 (tested)."""
        total = self.base_value() + self.contributions(x).sum(axis=1)
        return float(np.abs(total - self.raw_output(x)).max())
