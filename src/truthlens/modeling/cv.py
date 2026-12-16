"""Grouped, stratified, repeated cross-validation and score uncertainty."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

Split = tuple[NDArray[np.int_], NDArray[np.int_]]


def grouped_splits(
    y: NDArray[np.int_],
    groups: NDArray[np.int_],
    n_splits: int,
    n_repeats: int,
    seed: int,
) -> list[list[Split]]:
    """Per repeat, a list of (train, test) index pairs. Never a random split."""
    repeats: list[list[Split]] = []
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed + r
        )
        repeats.append([(tr, te) for tr, te in sgkf.split(np.zeros(len(y)), y, groups)])
    return repeats


def check_split_integrity(splits: list[list[Split]], groups: NDArray[np.int_]) -> None:
    """Raise if any group appears on both sides of a split."""
    for repeat in splits:
        for tr, te in repeat:
            overlap = set(groups[tr]) & set(groups[te])
            if overlap:
                raise AssertionError(
                    f"group(s) {sorted(overlap)[:3]} in train and test"
                )


def safe_auc(y: NDArray[np.int_], p: NDArray[np.float64]) -> float:
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float("nan")


def cross_val_oof(
    factory: Callable[[], Any],
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    repeats: list[list[Split]],
) -> tuple[NDArray[np.float64], list[float]]:
    """Out-of-fold probabilities per repeat (shape repeats x n) and fold AUCs."""
    oof = np.full((len(repeats), len(y)), np.nan)
    fold_aucs: list[float] = []
    for r, splits in enumerate(repeats):
        for tr, te in splits:
            model = factory()
            model.fit(x[tr], y[tr])
            oof[r, te] = model.predict_proba(x[te])[:, 1]
            fold_aucs.append(safe_auc(y[te], oof[r, te]))
    return oof, fold_aucs


def bootstrap_ci(
    y: NDArray[np.int_],
    p: NDArray[np.float64],
    metric: Callable[[NDArray[np.int_], NDArray[np.float64]], float],
    n_boot: int,
    seed: int,
    groups: NDArray[np.int_] | None = None,
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval. Resamples groups if given."""
    rng = np.random.default_rng(seed)
    point = metric(y, p)
    stats: list[float] = []
    if groups is None:
        units = np.arange(len(y))
        members = {i: np.array([i]) for i in units}
    else:
        units = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in units}
    for _ in range(n_boot):
        pick = rng.choice(units, size=len(units), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        if len(set(y[idx].tolist())) < 2:
            continue
        stats.append(metric(y[idx], p[idx]))
    if not stats:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)])
    return (float(arr.mean()), float(arr.std())) if arr.size else (float("nan"),) * 2
