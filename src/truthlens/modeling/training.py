"""Train job body: compare, search (nested), calibrate, choose thresholds, ship."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from truthlens.config import AppConfig
from truthlens.docs_util import md_table, update_section
from truthlens.errors import ConfigError
from truthlens.modeling import trainer as T
from truthlens.modeling.calibration import (
    Calibrator,
    choose_thresholds,
    reliability_bins,
)
from truthlens.modeling.curves import write_curves
from truthlens.modeling.cv import (
    bootstrap_ci,
    check_split_integrity,
    cross_val_oof,
    grouped_splits,
    mean_std,
    safe_auc,
)
from truthlens.modeling.dataset import family_of, feature_columns
from truthlens.modeling.store import ModelRegistry

Progress = Callable[[float, str], None]


def load_training_table(work_dir: Path, cfg: AppConfig) -> pd.DataFrame:
    """Join features with the audit's group ids."""
    feats, groups = work_dir / "features.csv", work_dir / "groups.csv"
    if not feats.exists():
        raise ConfigError("Run the feature extraction job first.")
    if not groups.exists():
        raise ConfigError("Run the data audit first (it creates the groups).")
    df = pd.read_csv(feats).merge(
        pd.read_csv(groups)[["key", "group_id"]], on="key", how="inner"
    )
    if len(df) < 20 or df["label"].nunique() < 2:
        raise ConfigError("Not enough labelled videos to train.")
    return df


def matrix(
    df: pd.DataFrame, cfg: AppConfig
) -> tuple[NDArray[np.float64], NDArray[np.int_], NDArray[np.int_], list[str]]:
    cols = [c for c in feature_columns(df, cfg.features.use_metadata)
            if family_of(c) in cfg.features.enabled or family_of(c) == "metadata"]  # fmt: skip
    x = df[cols].to_numpy(dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    medians = np.nanmedian(x, axis=0)
    x = np.where(
        np.isnan(x), medians, x
    )  # keeps every model happy and is stored nowhere
    return x, df["label"].to_numpy(dtype=int), df["group_id"].to_numpy(dtype=int), cols


def _diagnose(
    x: NDArray[np.float64], y: NDArray[np.int_], g: NDArray[np.int_], cfg: AppConfig
) -> dict[str, Any]:
    """One diagnosis pass when AUC is below the floor (label map, groups, NaN, shuffle)."""
    rng = np.random.default_rng(cfg.cv.seed)
    reps = grouped_splits(y, g, cfg.cv.n_splits, 1, cfg.cv.seed)
    _, shuf = cross_val_oof(
        T.factory_for("rf", T.default_params("rf"), cfg, 0), x, rng.permutation(y), reps
    )
    return {
        "classes": {
            int(k): int(v)
            for k, v in zip(*np.unique(y, return_counts=True), strict=True)
        },
        "n_groups": int(len(set(g.tolist()))),
        "constant_columns": int((x.std(axis=0) < 1e-9).sum()),
        "shuffled_label_auc": mean_std(shuf)[0],
    }


def run_training(
    cfg: AppConfig,
    work_dir: Path,
    docs_dir: Path,
    registry: ModelRegistry,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    def step(frac: float, msg: str) -> None:
        if cancelled and cancelled():
            raise ConfigError("Cancelled.")
        if progress:
            progress(frac, msg)

    df = load_training_table(work_dir, cfg)
    x, y, g, cols = matrix(df, cfg)
    n_splits = max(
        2, min(cfg.cv.n_splits, len(set(g.tolist())), int(np.bincount(y).min()))
    )
    repeats = grouped_splits(y, g, n_splits, cfg.cv.n_repeats, cfg.cv.seed)
    check_split_integrity(repeats, g)

    step(0.05, "comparing candidates (same features, same grouped CV)")
    comparison = T.compare_candidates(x, y, repeats, cfg)
    ranked = sorted(comparison, key=lambda n: -comparison[n]["auc_mean"])
    shortlist = ranked[:3]

    nested: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(shortlist):
        step(0.15 + 0.5 * i / len(shortlist), f"nested search: {name}")
        nested[name] = T.nested_cv(name, x, y, g, cfg, repeats[0])
    winner, reason = T.pick_winner(nested)

    step(0.7, f"final hyperparameter search for {winner} on all data")
    params = T.random_search(winner, x, y, g, cfg, cfg.cv.seed + 999)
    model = T.final_fit(winner, params, x, y, cfg)

    step(0.8, "calibrating on out-of-fold predictions")
    oof = nested[winner]["oof"]
    cal = Calibrator.fit(oof, y, cfg.model.calibration)
    cal_oof = cal.transform(oof)
    low, high, unc = choose_thresholds(cal_oof, y, (cfg.verdict.low, cfg.verdict.high))
    auc_p, auc_lo, auc_hi = bootstrap_ci(
        y, oof, safe_auc, cfg.rigor.n_bootstrap, cfg.cv.seed, g
    )
    ap_p, ap_lo, ap_hi = bootstrap_ci(
        y,
        oof,
        lambda a, b: float(average_precision_score(a, b)),
        cfg.rigor.n_bootstrap,
        cfg.cv.seed,
        g,
    )
    clipped = np.clip(cal_oof, 1e-4, 1 - 1e-4)
    metrics = {
        "nested_auc": {"point": auc_p, "ci95": [auc_lo, auc_hi]},
        "nested_pr_auc": {"point": ap_p, "ci95": [ap_lo, ap_hi]},
        "brier": float(brier_score_loss(y, cal_oof)),
        "log_loss": float(log_loss(y, clipped)),
        "share_uncertain": unc,
    }

    write_curves(
        y,
        oof,
        cal_oof,
        reliability_bins(cal_oof, y),
        (auc_p, auc_lo, auc_hi),
        (low, high),
        docs_dir / "figures",
    )

    diag: dict[str, Any] | None = None
    if auc_p < 0.60:
        step(0.85, "AUC below 0.60: one diagnosis pass")
        diag = _diagnose(x, y, g, cfg)

    step(0.9, "novelty model and saving")
    novelty = IsolationForest(n_estimators=200, random_state=cfg.cv.seed).fit(x)
    novelty_cut = float(np.percentile(novelty.decision_function(x), 5))
    files_hash = hashlib.sha256(
        b"".join((work_dir / f).read_bytes() for f in ("features.csv", "groups.csv"))
    ).hexdigest()
    manifest = {
        "model_name": winner,
        "params": params,
        "features": cols,
        "calibrator": cal.to_dict(),
        "thresholds": {"low": low, "high": high},
        "metrics": metrics,
        "comparison": {
            k: {kk: vv for kk, vv in v.items() if kk != "fold_aucs"}
            for k, v in comparison.items()
        },
        "nested": {
            k: {kk: vv for kk, vv in v.items() if kk != "oof"}
            for k, v in nested.items()
        },
        "reliability": reliability_bins(cal_oof, y),
        "selection_reason": reason,
        "seed": cfg.cv.seed,
        "n_videos": int(len(y)),
        "n_groups": int(len(set(g.tolist()))),
        "config_sha256": cfg.digest(),
        "config": cfg.model_dump(),
        "data_files_sha256": files_hash,
        "diagnosis": diag,
        "novelty_cut": novelty_cut,
    }
    extras = {
        "train_x": x,
        "train_y": y,
        "novelty": novelty,
        "novelty_cut": novelty_cut,
    }
    version = registry.save(
        model, extras, json.loads(json.dumps(manifest, default=float))
    )
    write_selection_docs(docs_dir, manifest, version)
    step(1.0, f"saved {version}")
    return {"version": version, "model": winner, "metrics": metrics, "reason": reason}


def write_selection_docs(docs_dir: Path, m: dict[str, Any], version: str) -> None:
    comp = m["comparison"]
    nest = m["nested"]
    rows = [
        [
            n,
            c["auc_mean"],
            c["auc_std"],
            nest[n]["auc_mean"] if n in nest else "-",
            nest[n]["auc_std"] if n in nest else "-",
        ]
        for n, c in sorted(comp.items(), key=lambda kv: -kv[1]["auc_mean"])
    ]
    mt = m["metrics"]
    body = [
        f"## Selection result (model {version})",
        "",
        md_table(
            [
                "candidate",
                "grouped-CV AUC (defaults)",
                "std",
                "nested-CV AUC (tuned)",
                "std",
            ],
            rows,
        ),
        "",
        f"**Chosen: {m['model_name']}.** {m['selection_reason']}",
        "",
        f"- Reported estimate (nested grouped CV, out-of-fold): ROC-AUC {mt['nested_auc']['point']:.3f} "
        f"(95% CI {mt['nested_auc']['ci95'][0]:.3f} to {mt['nested_auc']['ci95'][1]:.3f}), "
        f"PR-AUC {mt['nested_pr_auc']['point']:.3f}.",
        f"- Shipped object: one {m['model_name']} fitted on all {m['n_videos']} videos with "
        f"hyperparameters {m['params']}. Its calibrator ({m['calibrator']['kind']}) is fitted "
        "on the out-of-fold predictions. The estimate above is not the score of the shipped fit.",
        f"- Verdict thresholds from out-of-fold predictions: likely real below {m['thresholds']['low']:.2f}, "
        f"likely AI above {m['thresholds']['high']:.2f}; {mt['share_uncertain']:.0%} of videos are uncertain.",
        f"- Calibration quality: Brier {mt['brier']:.3f}, log-loss {mt['log_loss']:.3f}.",
    ]
    if m.get("diagnosis"):
        body += [
            "",
            f"**Below the 0.60 floor.** One diagnosis pass: {m['diagnosis']}. Reported as is.",
        ]
    update_section(
        docs_dir / "MODEL_SELECTION.md", "result", "\n".join(body), "# Model selection"
    )
    update_section(
        docs_dir / "EVALUATION.md",
        "model",
        "## 3. Model comparison and result\n\n" + "\n".join(body[2:]),
        "# Evaluation",
    )
