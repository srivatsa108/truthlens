"""Score every tabular candidate on fixed held-out sources and a leave-source-out rotation.

Reads features.csv written by the extract job. Never uses filenames as features: they only
define the source groups. Videos are not opened here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from truthlens.cnn.frames import source_group
from truthlens.config import load_config
from truthlens.modeling.dataset import feature_columns
from truthlens.modeling.trainer import default_params, make_model

TEST_SOURCES = {
    "real:standup_harshgujral",
    "ai:alvaya",
    "ai:thomas",
}  # same as the CNN branch
CANDIDATES = ["logistic", "tree", "rf", "gb", "mlp"]


def _xy(df: pd.DataFrame, cols: list[str], med: pd.Series) -> np.ndarray:
    return df[cols].fillna(med).to_numpy(dtype=float)


def fit_score(
    name: str, tr: pd.DataFrame, te: pd.DataFrame, cols: list[str], cfg
) -> np.ndarray:  # type: ignore[no-untyped-def]
    med = tr[cols].median()
    model = make_model(name, default_params(name), cfg.cv.seed, cfg.model.n_estimators)
    model.fit(_xy(tr, cols, med), tr["label"].to_numpy(dtype=int))
    return np.asarray(model.predict_proba(_xy(te, cols, med))[:, 1])


def rotation_folds(df: pd.DataFrame) -> list[set[str]]:
    """4 folds: each holds out one real source and a balanced share of AI sources."""
    real = sorted(s for s in df["source"].unique() if s.startswith("real:"))
    ai = df[df["label"] == 1].groupby("source").size().sort_values(ascending=False)
    folds: list[set[str]] = [{r} for r in real]
    load = [0] * len(folds)
    for src, n in ai.items():
        k = int(np.argmin(load))
        folds[k].add(str(src))
        load[k] += int(n)
    return folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--config", default="config/truthlens.toml")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cfg = load_config(Path(a.config))
    df = pd.read_csv(a.features)
    df["source"] = [
        source_group(n, int(lab))
        for n, lab in zip(df["name"], df["label"], strict=True)
    ]
    cols = feature_columns(df)
    held = df["source"].isin(TEST_SOURCES)
    tr, te = df[~held], df[held]
    print(
        f"features={len(cols)} train={len(tr)} heldout={len(te)} (real {int((te.label == 0).sum())}, AI {int((te.label == 1).sum())})"
    )
    out: dict[str, dict[str, object]] = {}
    for name in CANDIDATES:
        p = fit_score(name, tr, te, cols, cfg)
        h_auc = float(roc_auc_score(te["label"], p))
        aucs = []
        for fold in rotation_folds(df):
            m = df["source"].isin(fold)
            pf = fit_score(name, df[~m], df[m], cols, cfg)
            aucs.append(float(roc_auc_score(df[m]["label"], pf)))
        out[name] = {
            "heldout_auc": h_auc,
            "rotation_aucs": aucs,
            "rotation_mean": float(np.mean(aucs)),
            "rotation_std": float(np.std(aucs)),
        }
        print(
            f"{name:9s} held-out AUC {h_auc:.3f} | rotation {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}  folds {[round(x, 3) for x in aucs]}",
            flush=True,
        )
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
