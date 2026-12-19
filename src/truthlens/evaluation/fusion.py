"""Fusion: logistic regression on out-of-fold scores of the base models (Platt-style)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from truthlens.domain.interfaces import LabeledVideo
from truthlens.evaluation.splits import Idx, rotation_folds

Scores = NDArray[np.float64]
# A base model: fit on `tr`, return scores for `te` (indices into the full table).
BaseFn = Callable[[Idx, Idx, int], Scores]


def _logit(p: Scores) -> Scores:
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.asarray(np.log(p / (1 - p)))


class Stacker:
    """Combines base-model scores; fitted on out-of-fold scores only."""

    def __init__(self, c: float = 1.0) -> None:
        self._lr = LogisticRegression(C=c, max_iter=1000)

    def fit(self, cols: list[Scores], y: NDArray[np.int_]) -> Stacker:
        self._lr.fit(np.column_stack([_logit(c) for c in cols]), y)
        return self

    def predict(self, cols: list[Scores]) -> Scores:
        return np.asarray(
            self._lr.predict_proba(np.column_stack([_logit(c) for c in cols]))[:, 1]
        )

    @property
    def weights(self) -> list[float]:
        return [float(w) for w in self._lr.coef_[0]]


def fuse(
    items: list[LabeledVideo],
    y: NDArray[np.int_],
    bases: list[BaseFn],
    train: Idx,
    test: Idx,
    seed: int,
) -> tuple[Scores, list[float]]:
    """Fit base models on `train`, learn the stacker from their out-of-fold scores
    (rotation inside `train` only), and score `test`."""
    inner = rotation_folds(items, train)
    oof = [np.full(len(items), np.nan) for _ in bases]
    for k, (tr, te) in enumerate(inner):
        for b, fn in enumerate(bases):
            oof[b][te] = fn(tr, te, seed + k)
    stack = Stacker().fit([o[train] for o in oof], y[train])
    outs = [fn(train, test, seed) for fn in bases]
    return stack.predict(outs), stack.weights
