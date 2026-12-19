"""SHAP on the fitted model itself (never on a calibration wrapper)."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from numpy.typing import NDArray
from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(1.0 / (1.0 + np.exp(-z)))


class ShapExplainer:
    """Contributions are in the model's raw output units.

    Random Forest and decision tree: raw output = P(AI) from the forest.
    Gradient boosting and logistic regression: raw output = log-odds.
    Neural network (MLP): raw output = P(AI), explained with Kernel SHAP.
    `to_probability` maps raw output to an uncalibrated probability monotonically;
    the calibrator then maps that to the shown p_fake (also monotonic), so the
    ranking of evidence is preserved.
    """

    def __init__(self, model: Any, background: NDArray[np.float64]) -> None:
        self._model = model
        self._linear = isinstance(model, Pipeline)
        self._net = self._linear and isinstance(model[-1], MLPClassifier)
        self._ensemble = isinstance(model, VotingClassifier)
        if self._ensemble:
            bg = shap.kmeans(np.asarray(background), 15)
            self._explainer = shap.KernelExplainer(
                lambda z: model.predict_proba(z)[:, 1],
                bg,
            )
            self._logit = False
            self._pre = None
        elif self._net:
            # Neural network: model-agnostic Kernel SHAP on P(AI), summarised background.
            self._pre = model[:-1]
            bg = shap.kmeans(np.asarray(self._pre.transform(background)), 15)
            clf = model[-1]
            self._explainer = shap.KernelExplainer(
                lambda z: clf.predict_proba(z)[:, 1], bg
            )
            self._logit = False
        elif self._linear:
            self._pre = model[:-1]
            clf = model[-1]
            self._explainer = shap.LinearExplainer(clf, self._pre.transform(background))
            self._logit = True
        else:
            self._explainer = shap.TreeExplainer(model)
            self._logit = type(model).__name__ == "GradientBoostingClassifier"

    def _x(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        pre = getattr(self, "_pre", None)
        if pre is not None:
            return np.asarray(pre.transform(x))
        return x

    def contributions(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        xs = self._x(x)
        vals = (
            self._explainer.shap_values(xs, nsamples=300, silent=True)
            if self._net
            else self._explainer.shap_values(xs)
        )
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
