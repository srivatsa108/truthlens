"""Candidate models, grouped CV comparison, nested search and the final fit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from truthlens.config import AppConfig
from truthlens.modeling.cv import (
    Split,
    cross_val_oof,
    mean_std,
    safe_auc,
)

# When candidates are within one fold std of the best, prefer the first of these.
# Random Forest first: exact SHAP, no scaling, stable on small tabular data.
PREFERENCE = ["rf", "logistic", "tree", "gb", "mlp", "ensemble"]

Params = dict[str, Any]


def make_model(
    name: str, params: Params, seed: int, n_estimators: int
) -> BaseEstimator:
    if name == "ensemble":
        estimators = [
            (
                "logistic",
                make_model("logistic", default_params("logistic"), seed, n_estimators),
            ),
            ("tree", make_model("tree", default_params("tree"), seed, n_estimators)),
            ("rf", make_model("rf", default_params("rf"), seed, n_estimators)),
            ("gb", make_model("gb", default_params("gb"), seed, n_estimators)),
            ("mlp", make_model("mlp", default_params("mlp"), seed, n_estimators)),
        ]
        weights = params.get("weights")
        return VotingClassifier(
            estimators=estimators,
            voting="soft",
            weights=weights,
        )
    if name == "logistic":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=seed, **params)),
            ]
        )
    if name == "tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "rf":
        kw = {
            "n_estimators": n_estimators,
            "n_jobs": -1,
            "random_state": seed,
            **params,
        }
        return RandomForestClassifier(**kw)
    if name == "gb":
        return GradientBoostingClassifier(random_state=seed, **params)
    if name == "mlp":
        kw = dict(params)
        kw["hidden_layer_sizes"] = tuple(kw.pop("hidden_layer_sizes"))
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(max_iter=800, random_state=seed, **kw),
                ),
            ]
        )
    raise ValueError(f"unknown candidate {name!r}")


def default_params(name: str) -> Params:
    table: dict[str, Params] = {
        "ensemble": {"weights": None},
        "logistic": {"alpha": 1.0},
        "tree": {"max_depth": 4, "min_samples_leaf": 5},
        "rf": {"max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"},
        "mlp": {
            "hidden_layer_sizes": [32, 16],
            "alpha": 1e-2,
            "learning_rate_init": 1e-3,
        },
        "gb": {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 2,
            "subsample": 0.8,
        },
    }
    return table[name]


def _pick(rng: np.random.Generator, options: list[Any]) -> Any:
    return options[int(rng.integers(len(options)))]


def sample_params(name: str, rng: np.random.Generator) -> Params:
    """One random configuration from a small, fixed search space."""
    if name == "ensemble":
        return {"weights": None}
    if name == "logistic":
        return {"alpha": float(10 ** rng.uniform(-2, 3))}
    if name == "tree":
        return {
            "max_depth": _pick(rng, [2, 3, 4, 6, 8]),
            "min_samples_leaf": _pick(rng, [2, 5, 10, 20]),
        }
    if name == "rf":
        return {
            "max_depth": _pick(rng, [None, 4, 8, 12]),
            "min_samples_leaf": _pick(rng, [1, 2, 4, 8]),
            "max_features": _pick(rng, ["sqrt", "log2", 0.3, 0.5]),
        }
    if name == "mlp":
        return {
            "hidden_layer_sizes": _pick(rng, [[16], [32], [32, 16], [64, 32]]),
            "alpha": float(10 ** rng.uniform(-4, -1)),
            "learning_rate_init": float(10 ** rng.uniform(-3.3, -2)),
        }
    return {
        "n_estimators": _pick(rng, [50, 100, 200]),
        "learning_rate": float(10 ** rng.uniform(-2.3, -0.7)),
        "max_depth": _pick(rng, [1, 2, 3]),
        "subsample": _pick(rng, [0.6, 0.8, 1.0]),
    }


def factory_for(
    name: str, params: Params, cfg: AppConfig, seed: int
) -> Callable[[], Any]:
    return lambda: make_model(name, params, seed, cfg.model.n_estimators)


def compare_candidates(
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    repeats: list[list[Split]],
    cfg: AppConfig,
) -> dict[str, dict[str, Any]]:
    """Same features, same grouped CV, default hyperparameters (no tuning yet)."""
    out: dict[str, dict[str, Any]] = {}
    for name in cfg.model.candidates:
        oof, folds = cross_val_oof(
            factory_for(name, default_params(name), cfg, cfg.cv.seed), x, y, repeats
        )
        repeat_aucs = [safe_auc(y, oof[r]) for r in range(oof.shape[0])]
        m, s = mean_std(folds)
        out[name] = {
            "auc_mean": m,
            "auc_std": s,
            "repeat_auc": repeat_aucs,
            "fold_aucs": folds,
        }
    return out


def inner_score(
    name: str,
    params: Params,
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    groups: NDArray[np.int_],
    cfg: AppConfig,
    seed: int,
) -> float:
    sgkf = StratifiedGroupKFold(cfg.model.inner_splits, shuffle=True, random_state=seed)
    aucs: list[float] = []
    for tr, te in sgkf.split(x, y, groups):
        m = make_model(name, params, seed, min(cfg.model.n_estimators, 150))
        m.fit(x[tr], y[tr])
        aucs.append(safe_auc(y[te], m.predict_proba(x[te])[:, 1]))
    return mean_std(aucs)[0]


def random_search(
    name: str,
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    groups: NDArray[np.int_],
    cfg: AppConfig,
    seed: int,
) -> Params:
    """At most `search_budget` configurations, scored by an inner grouped loop."""
    rng = np.random.default_rng(seed)
    best, best_score = default_params(name), -1.0
    for _ in range(cfg.model.search_budget):
        params = sample_params(name, rng)
        score = inner_score(name, params, x, y, groups, cfg, seed)
        if np.isfinite(score) and score > best_score:
            best, best_score = params, score
    return best


def nested_cv(
    name: str,
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    groups: NDArray[np.int_],
    cfg: AppConfig,
    outer: list[Split],
) -> dict[str, Any]:
    """Outer folds are used only for reporting; the search sees training data only."""
    oof = np.full(len(y), np.nan)
    folds: list[float] = []
    for k, (tr, te) in enumerate(outer):
        params = random_search(name, x[tr], y[tr], groups[tr], cfg, cfg.cv.seed + k)
        m = make_model(name, params, cfg.cv.seed, cfg.model.n_estimators)
        m.fit(x[tr], y[tr])
        oof[te] = m.predict_proba(x[te])[:, 1]
        folds.append(safe_auc(y[te], oof[te]))
    mean, std = mean_std(folds)
    return {"auc_mean": mean, "auc_std": std, "fold_aucs": folds, "oof": oof}


def pick_winner(results: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Best mean AUC; within one fold std of it, prefer by PREFERENCE. Returns reason."""
    best = max(results, key=lambda n: results[n]["auc_mean"])
    bm, bs = results[best]["auc_mean"], results[best]["auc_std"]
    tied = [n for n in results if results[n]["auc_mean"] >= bm - bs]
    chosen = min(tied, key=PREFERENCE.index)
    if chosen == best:
        return chosen, f"{best} has the highest mean AUC."
    return chosen, (
        f"{chosen} is within one fold standard deviation of {best} "
        f"(best mean AUC), so the tie-break picks the more explainable model."
    )


def final_fit(
    name: str,
    params: Params,
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    cfg: AppConfig,
) -> BaseEstimator:
    model = make_model(name, params, cfg.cv.seed, cfg.model.n_estimators)
    model.fit(x, y)
    return model
