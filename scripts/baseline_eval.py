"""Developer tool: score baseline A (hand-crafted features) on the shared evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from truthlens.config import load_config
from truthlens.domain.interfaces import LabeledVideo
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    summarize,
)
from truthlens.modeling.cv import mean_std, safe_auc
from truthlens.modeling.dataset import family_of, feature_columns, item_key
from truthlens.modeling.trainer import default_params, make_model

HERE = Path(__file__).resolve().parents[1]
DATA = HERE.parent / "data"


def main() -> int:
    cfg = load_config()
    items = [
        LabeledVideo(p, p.name, 0)
        for p in sorted((DATA / "original_videos").glob("*.mp4"))
    ]
    items += [
        LabeledVideo(p, p.name, 1) for p in sorted((DATA / "fake_reels").glob("*.mp4"))
    ]
    df = pd.read_csv(HERE / "work" / "features.csv").set_index("key")
    df = df.loc[[item_key(i) for i in items]]  # same order as every other model
    cols = [
        c
        for c in feature_columns(df.reset_index(), False)
        if family_of(c) in cfg.features.enabled
    ]
    x = df[cols].to_numpy(dtype=float)
    x = np.where(np.isfinite(x), x, np.nan)
    x = np.where(
        np.isnan(x), np.nanmedian(x, axis=0), x
    )  # medians from all rows, unsupervised
    y = labels_of(items)
    train, test = heldout_split(items)
    folds = rotation_folds(items)
    inner = rotation_folds(items, train)  # selection uses the training side only
    print(f"features={len(cols)} rows={len(items)}", flush=True)

    def fit_predict(name: str, tr: np.ndarray, te: np.ndarray, seed: int) -> np.ndarray:
        m = make_model(name, default_params(name), seed, cfg.model.n_estimators)
        m.fit(x[tr], y[tr])
        return np.asarray(m.predict_proba(x[te])[:, 1])

    inner_auc: dict[str, float] = {}
    for name in ("logistic", "tree", "rf", "gb", "mlp"):
        aucs = [
            safe_auc(y[te], fit_predict(name, tr, te, k))
            for k, (tr, te) in enumerate(inner)
        ]
        inner_auc[name] = mean_std(aucs)[0]
        print(
            f"inner rotation (train side only) {name}: {inner_auc[name]:.3f}",
            flush=True,
        )
    best = max(inner_auc, key=lambda n: inner_auc[n])
    held = np.clip(fit_predict(best, train, test, 0), 0.02, 0.98)
    oof = np.full(len(items), np.nan)
    for k, (tr, te) in enumerate(folds):
        oof[te] = np.clip(fit_predict(best, tr, te, k), 0.02, 0.98)
    rep = summarize(y, held, test, oof, folds)
    save_scores(
        HERE / "work" / "scores" / "baseline_a.npz",
        [item_key(i) for i in items],
        held,
        oof,
    )
    print(f"RESULT baseline_a ({best})", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
