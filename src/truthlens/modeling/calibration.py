"""Probability calibration fitted on out-of-fold predictions. Monotonic, in [0, 1]."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-4


def _logit(p: NDArray[np.float64]) -> NDArray[np.float64]:
    q = np.clip(p, _EPS, 1 - _EPS)
    return np.asarray(np.log(q / (1 - q)))


class Calibrator:
    """Platt (logistic on logit) or isotonic, stored as plain numbers."""

    def __init__(self, kind: str, params: dict[str, Any]) -> None:
        self.kind, self.params = kind, params

    @classmethod
    def fit(
        cls, raw: NDArray[np.float64], y: NDArray[np.int_], kind: str
    ) -> Calibrator:
        if kind == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(raw, y)
            return cls(
                kind,
                {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
            )
        lr = LogisticRegression(alpha=1e-6).fit(_logit(raw).reshape(-1, 1), y)
        return cls(
            "platt",
            {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])},
        )

    def transform(self, raw: NDArray[np.float64] | float) -> NDArray[np.float64]:
        arr = np.atleast_1d(np.asarray(raw, dtype=np.float64))
        if self.kind == "isotonic":
            out = np.interp(arr, self.params["x"], self.params["y"])
        else:
            z = self.params["a"] * _logit(arr) + self.params["b"]
            out = 1.0 / (1.0 + np.exp(-z))
        return np.asarray(np.clip(out, 0.0, 1.0), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Calibrator:
        return cls(d["kind"], d["params"])


def reliability_bins(
    p: NDArray[np.float64], y: NDArray[np.int_], n_bins: int = 5
) -> list[dict[str, float]]:
    """Observed AI rate per probability bin, for the calibration statement."""
    edges = np.linspace(0, 1, n_bins + 1)
    out: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        out.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "n": float(m.sum()),
                "observed_fake": float(y[m].mean()) if m.any() else float("nan"),
            }
        )
    return out


def choose_thresholds(
    p: NDArray[np.float64],
    y: NDArray[np.int_],
    default: tuple[float, float],
    target: float = 0.85,
) -> tuple[float, float, float]:
    """Pick (low, high) from out-of-fold predictions; fall back to the defaults.

    low: largest t whose below-t group is at least `target` real.
    high: smallest t whose above-t group is at least `target` fake.
    Returns (low, high, share_uncertain).
    """
    low, high = default
    grid = np.round(np.arange(0.2, 0.81, 0.01), 2)
    ok_low = [
        t
        for t in grid
        if t <= 0.5 and (p < t).sum() >= 10 and 1 - y[p < t].mean() >= target
    ]
    ok_high = [
        t
        for t in grid
        if t >= 0.5 and (p > t).sum() >= 10 and y[p > t].mean() >= target
    ]
    if ok_low:
        low = float(max(ok_low))
    if ok_high:
        high = float(min(ok_high))
    if low >= high:
        low, high = default
    unc = float(((p >= low) & (p <= high)).mean())
    return low, high, unc
