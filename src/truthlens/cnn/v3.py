"""CNN v3 improvements: temporal embedding pooling, source balancing, and calibration.

Everything that selects a hyperparameter, scaler, or calibrator uses ONLY the
training fold's own source groups — never TEST_SOURCES and never the outer val fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from truthlens.modeling.cv import safe_auc

ALPHA_GRID: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
_EPS = 1e-4


def logit(p: NDArray[np.float64]) -> NDArray[np.float64]:
    q = np.clip(p, _EPS, 1.0 - _EPS)
    return np.asarray(np.log(q / (1.0 - q)), dtype=np.float64)


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


def pool_embeddings(
    emb: NDArray[np.float32],
    *,
    l2_norm: bool = True,
    include_temporal: bool = False,
) -> NDArray[np.float64]:
    """Pool (N, T, D) frame embeddings into (N, F) video vectors.

    - l2_norm: unit-normalize each frame embedding to suppress magnitude/gain drift.
    - include_temporal: append per-dim std across frames and consecutive cosine
      distance summary (mean, std, max).
    """
    x = emb.astype(np.float64, copy=True)
    if l2_norm:
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        x = x / np.maximum(norms, 1e-8)

    parts: list[NDArray[np.float64]] = [x.mean(axis=1)]
    if include_temporal:
        parts.append(x.std(axis=1))
        # Consecutive cosine similarity -> distance in [0, 2]
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        u = x / np.maximum(n, 1e-8)
        if x.shape[1] >= 2:
            cos_sim = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)
            cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)
            td = np.stack(
                [cos_dist.mean(axis=1), cos_dist.std(axis=1), cos_dist.max(axis=1)],
                axis=1,
            )
        else:
            td = np.zeros((len(x), 3), dtype=np.float64)
        parts.append(td)
    return np.concatenate(parts, axis=1)


def source_balanced_weights(
    groups: list[str], y: NDArray[np.int_]
) -> NDArray[np.float64]:
    """Equal total weight per source within each class, and equal total per class."""
    n = len(y)
    w = np.ones(n, dtype=np.float64)
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        if cls_idx.size == 0:
            continue
        counts: dict[str, int] = {}
        for i in cls_idx:
            g = groups[int(i)]
            counts[g] = counts.get(g, 0) + 1
        n_src = len(counts)
        target_per_src = (0.5 * n) / max(n_src, 1)
        for i in cls_idx:
            w[int(i)] = target_per_src / counts[groups[int(i)]]
    return w


def inner_source_splits(
    y: NDArray[np.int_], groups: list[str]
) -> list[tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Leave-one-real-source-out splits inside a training subset, zero leakage."""
    real_sources = sorted({groups[i] for i in range(len(y)) if int(y[i]) == 0})
    ai_counts: dict[str, int] = {}
    for i in range(len(y)):
        if int(y[i]) == 1:
            g = groups[i]
            ai_counts[g] = ai_counts.get(g, 0) + 1

    if len(real_sources) >= 2 and len(ai_counts) >= len(real_sources):
        folds_ai: list[list[str]] = [[] for _ in real_sources]
        load = [0] * len(real_sources)
        for s in sorted(ai_counts, key=lambda a: (-ai_counts[a], a)):
            j = load.index(min(load))
            folds_ai[j].append(s)
            load[j] += ai_counts[s]
        splits: list[tuple[NDArray[np.int_], NDArray[np.int_]]] = []
        for j, r in enumerate(real_sources):
            held = {r, *folds_ai[j]}
            te = np.array([i for i, g in enumerate(groups) if g in held], dtype=int)
            tr = np.array([i for i, g in enumerate(groups) if g not in held], dtype=int)
            if len(set(y[tr])) == 2 and len(set(y[te])) == 2:
                splits.append((tr, te))
        if splits:
            return splits

    # Fallback: StratifiedGroupKFold if source structure differs (e.g. unit tests)
    n_splits = min(3, len({groups[i] for i in range(len(y))}))
    if n_splits < 2:
        return []
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    return [
        (tr, te)
        for tr, te in sgkf.split(np.zeros(len(y)), y, groups)
        if len(set(y[tr])) == 2 and len(set(y[te])) == 2
    ]


def _make_pipeline(alpha: float, scaler_kind: str, seed: int) -> Pipeline:
    if scaler_kind == "center_l2":
        return Pipeline(
            [
                ("center", StandardScaler(with_std=False)),
                ("norm", Normalizer(norm="l2")),
                (
                    "clf",
                    LogisticRegression(alpha=alpha, max_iter=2000, random_state=seed),
                ),
            ]
        )
    if scaler_kind == "l2":
        return Pipeline(
            [
                ("norm", Normalizer(norm="l2")),
                (
                    "clf",
                    LogisticRegression(alpha=alpha, max_iter=2000, random_state=seed),
                ),
            ]
        )
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(alpha=alpha, max_iter=2000, random_state=seed)),
        ]
    )


@dataclass(frozen=True)
class PlattParams:
    a: float
    b: float

    def transform(self, p: NDArray[np.float64]) -> NDArray[np.float64]:
        return sigmoid(self.a * logit(p) + self.b)


def fit_platt(
    raw_oof: NDArray[np.float64],
    y: NDArray[np.int_],
    sample_weight: NDArray[np.float64] | None = None,
    alpha: float = 0.05,
) -> PlattParams:
    """Gentle Platt scaling fitted strictly on training-side OOF predictions."""
    ok = np.isfinite(raw_oof)
    z = logit(raw_oof[ok]).reshape(-1, 1)
    yk = y[ok]
    wk = None if sample_weight is None else sample_weight[ok]
    lr = LogisticRegression(alpha=alpha, max_iter=1000)
    lr.fit(z, yk, sample_weight=wk)
    a = float(lr.coef_[0, 0])
    # Enforce monotonicity (never invert a score from a degenerate inner fold)
    if a <= 0.0:
        return PlattParams(a=1.0, b=0.0)
    return PlattParams(a=a, b=float(lr.intercept_[0]))


@dataclass(frozen=True)
class FittedLinearBranch:
    pipe: Pipeline
    best_alpha: float
    inner_auc: float
    platt: PlattParams | None

    def predict(
        self, x: NDArray[np.float64], *, calibrate: bool = True
    ) -> NDArray[np.float64]:
        raw: NDArray[np.float64] = np.asarray(
            self.pipe.predict_proba(x)[:, 1], dtype=np.float64
        )
        if calibrate and self.platt is not None:
            return self.platt.transform(raw)
        return raw


def fit_linear_branch(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int_],
    groups_train: list[str],
    *,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
    scaler_kind: str = "standard",
    source_balanced: bool = False,
    calibrate: bool = True,
    seed: int = 0,
) -> FittedLinearBranch:
    """Fit LogisticRegression with inner source-grouped CV and optional Platt scaling."""
    splits = inner_source_splits(y_train, groups_train)
    best_alpha = 1.0
    best_score = -1.0
    best_oof = np.full(len(y_train), np.nan, dtype=np.float64)

    for alpha in alpha_grid:
        oof = np.full(len(y_train), np.nan, dtype=np.float64)
        aucs: list[float] = []
        for itr, iva in splits:
            pipe = _make_pipeline(alpha, scaler_kind, seed)
            if source_balanced:
                sw = source_balanced_weights(
                    [groups_train[int(i)] for i in itr], y_train[itr]
                )
                pipe.fit(x_train[itr], y_train[itr], clf__sample_weight=sw)
            else:
                pipe.fit(x_train[itr], y_train[itr])
            p_va = np.asarray(pipe.predict_proba(x_train[iva])[:, 1], dtype=np.float64)
            oof[iva] = p_va
            aucs.append(safe_auc(y_train[iva], p_va))
        if aucs:
            score = float(np.mean(aucs))
            if score > best_score:
                best_score = score
                best_alpha = alpha
                best_oof = oof

    final_pipe = _make_pipeline(best_alpha, scaler_kind, seed)
    sw_full = (
        source_balanced_weights(groups_train, y_train) if source_balanced else None
    )
    if sw_full is not None:
        final_pipe.fit(x_train, y_train, clf__sample_weight=sw_full)
    else:
        final_pipe.fit(x_train, y_train)

    platt: PlattParams | None = None
    if calibrate and np.isfinite(best_oof).sum() >= 20:
        platt = fit_platt(best_oof, y_train, sample_weight=sw_full)

    return FittedLinearBranch(
        pipe=final_pipe,
        best_alpha=best_alpha,
        inner_auc=best_score,
        platt=platt,
    )


def fit_score_fusion(
    p_branches_oof: NDArray[np.float64],
    y: NDArray[np.int_],
    groups: list[str],
    *,
    source_balanced: bool = True,
    alpha: float = 0.5,
) -> LogisticRegression:
    """Late fusion: regularized logistic regression over branch logits (N, K)."""
    z = logit(p_branches_oof)
    sw = source_balanced_weights(groups, y) if source_balanced else None
    lr = LogisticRegression(alpha=alpha, max_iter=1000)
    lr.fit(z, y, sample_weight=sw)
    return lr


def predict_score_fusion(
    fusion: LogisticRegression, p_branches: NDArray[np.float64]
) -> NDArray[np.float64]:
    z = logit(p_branches)
    return np.asarray(fusion.predict_proba(z)[:, 1], dtype=np.float64)


@dataclass(frozen=True)
class Metrics:
    auc: float
    acc: float
    bal_acc: float
    brier: float
    logloss: float
    real_mean: float
    ai_mean: float

    def fmt(self) -> str:
        return (
            f"AUC={self.auc:.3f} acc={self.acc:.3f} bal={self.bal_acc:.3f} "
            f"brier={self.brier:.3f} ll={self.logloss:.3f} "
            f"mean(R/A)={self.real_mean:.3f}/{self.ai_mean:.3f}"
        )


def compute_metrics(y: NDArray[np.int_], p: NDArray[np.float64]) -> Metrics:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    pred = (pc >= 0.5).astype(int)
    return Metrics(
        auc=safe_auc(y, pc),
        acc=float(np.mean(pred == y)),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        brier=float(brier_score_loss(y, pc)),
        logloss=float(log_loss(y, pc, labels=[0, 1])),
        real_mean=float(pc[y == 0].mean()),
        ai_mean=float(pc[y == 1].mean()),
    )
