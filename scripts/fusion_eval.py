"""Developer tool: fuse baseline A (RF on hand-crafted features) with CNN v2a."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from truthlens.cnn.heads import MeanPoolLogistic
from truthlens.config import load_config
from truthlens.evaluation.data import embeddings, feature_matrix, load_items
from truthlens.evaluation.fusion import fuse
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    summarize,
)
from truthlens.modeling.dataset import item_key
from truthlens.modeling.trainer import default_params, make_model

HERE = Path(__file__).resolve().parents[1]


def main() -> int:
    cfg = load_config()
    items = load_items(HERE.parent / "data", cfg)
    y = labels_of(items)
    xa = feature_matrix(items, HERE / "work" / "features.csv", cfg)
    xc = embeddings(HERE / "features_cache" / "cnn_emb_effb0.npy")

    def base_a(tr: np.ndarray, te: np.ndarray, seed: int) -> np.ndarray:
        m = make_model("rf", default_params("rf"), seed, cfg.model.n_estimators)
        m.fit(xa[tr], y[tr])
        return np.asarray(m.predict_proba(xa[te])[:, 1])

    def base_c(tr: np.ndarray, te: np.ndarray, seed: int) -> np.ndarray:
        return MeanPoolLogistic(seed=seed).fit(xc[tr], y[tr]).predict(xc[te])

    train, test = heldout_split(items)
    held, w = fuse(items, y, [base_a, base_c], train, test, 0)
    print("heldout stacker weights [A, CNN v2a]:", [round(v, 2) for v in w], flush=True)
    folds = rotation_folds(items)
    oof = np.full(len(items), np.nan)
    for k, (tr, te) in enumerate(folds):
        oof[te], w = fuse(items, y, [base_a, base_c], tr, te, 10 * k)
        print(f"fold {k + 1} weights", [round(v, 2) for v in w], flush=True)
    held, oof = np.clip(held, 0.02, 0.98), np.clip(oof, 0.02, 0.98)
    rep = summarize(y, held, test, oof, folds)
    save_scores(
        HERE / "work" / "scores" / "fusion.npz", [item_key(i) for i in items], held, oof
    )
    print("RESULT fusion", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
