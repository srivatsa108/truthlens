"""Developer tool: fit the chosen CNN recipe (v3) on all 312 videos and save it.

The recipe was selected on training-side rotation only. The shipped model has no
untouched test set any more, so its quality numbers are the out-of-fold ones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from truthlens.cnn.artifact import save_branch
from truthlens.cnn.pretrained import WEIGHTS
from truthlens.cnn.v3 import fit_linear_branch, pool_embeddings
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import labels_of, rotation_folds, sources_of
from truthlens.modeling.calibration import choose_thresholds
from truthlens.modeling.store import sha256_file

HERE = Path(__file__).resolve().parents[1]
RECIPE = {
    "l2_norm": True,
    "include_temporal": False,
    "scaler_kind": "standard",
    "source_balanced": True,
}


def main() -> int:
    cfg = load_config()
    items = load_items(HERE.parent / "data", cfg)
    y, src = labels_of(items), sources_of(items)
    emb = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    x = pool_embeddings(
        emb, l2_norm=RECIPE["l2_norm"], include_temporal=RECIPE["include_temporal"]
    )
    oof = np.load(HERE / "work" / "scores" / "cnn_v3.npz")[
        "oof"
    ]  # rotation OOF, same recipe
    folds = rotation_folds(items)
    fold_auc = [float(roc_auc_score(y[te], oof[te])) for _, te in folds]
    fold_acc = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    low, high, unc = choose_thresholds(oof, y, (cfg.verdict.low, cfg.verdict.high))
    branch = fit_linear_branch(
        x,
        y,
        src,
        scaler_kind=RECIPE["scaler_kind"],
        source_balanced=RECIPE["source_balanced"],
        calibrate=True,
        seed=0,
    )
    wsha = sha256_file(HERE / "models" / "pretrained" / WEIGHTS)
    manifest = {
        "model_name": "efficientnet_b0_frozen_embeddings + logistic (v3 recipe)",
        "kind": "cnn_embedding",
        "backbone": WEIGHTS,
        "backbone_sha256": wsha,
        "frames": 16,
        "frame_size": 160,
        "recipe": RECIPE,
        "thresholds": {"low": low, "high": high, "share_uncertain": unc},
        "clip": [cfg.output.clip_min, cfg.output.clip_max],
        "trained_on": {
            "videos": len(items),
            "real": int((y == 0).sum()),
            "ai": int((y == 1).sum()),
            "sources": len(set(src)),
        },
        "metrics": {
            "rotation_auc_mean": float(np.mean(fold_auc)),
            "rotation_auc_per_fold": fold_auc,
            "rotation_acc_at_0.5_mean": float(np.mean(fold_acc)),
            "rotation_acc_per_fold": fold_acc,
            "note": "leave-one-real-source-out out-of-fold scores; folds are spread across sources, not a CI",
        },
    }
    version = save_branch(HERE / "models" / "cnn", branch, manifest)
    print(
        "saved",
        version,
        "thresholds",
        (round(low, 2), round(high, 2)),
        "uncertain share",
        round(unc, 2),
    )
    print("alpha", branch.best_alpha, "platt", branch.platt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
