"""Train and promote the multi-scale CNN model (concat 160 px global + 2-crop 224 px).

Saves a new version (`v0002`) in the shared model registry while keeping `v0001`
completely intact for rollback. Border cropping (`crop_85pct`) is NOT adopted
because it was not validated on 4-fold rotation CV.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from truthlens.cnn.artifact import save_cnn
from truthlens.cnn.detector import concat_multiscale, cross_source_novelty_cut
from truthlens.cnn.pretrained import WEIGHTS
from truthlens.cnn.v3 import compute_metrics, fit_linear_branch
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    sources_of,
)
from truthlens.modeling.calibration import choose_thresholds
from truthlens.modeling.cv import bootstrap_ci, safe_auc
from truthlens.modeling.dataset import item_key
from truthlens.modeling.store import ModelRegistry, sha256_file

HERE = Path(__file__).resolve().parents[1]
COMPARISON = {
    "hand-crafted RF": {"auc_mean": 0.864, "auc_std": 0.160},
    "CNN from scratch": {"auc_mean": 0.803, "auc_std": 0.086},
    "EfficientNet + GRU": {"auc_mean": 0.749, "auc_std": 0.158},
    "EfficientNet + mean-pool (v2a)": {"auc_mean": 0.937, "auc_std": 0.041},
    "EfficientNet + source-balanced (v3 / v0001)": {
        "auc_mean": 0.958,
        "auc_std": 0.028,
    },
    "EfficientNet + 2-crop 224 px (v4)": {"auc_mean": 0.960, "auc_std": 0.023},
    "EfficientNet multiscale 160+2crop224 (v5 / shipped)": {
        "auc_mean": 0.970,
        "auc_std": 0.024,
    },
}
RECIPE = {
    "l2_norm": True,
    "include_temporal": False,
    "scaler_kind": "standard",
    "source_balanced": True,
    "multiscale": True,
}


def main() -> int:
    cfg = load_config()
    items = load_items(HERE.parent / "data", cfg)
    y, src = labels_of(items), sources_of(items)
    keys = [item_key(i) for i in items]
    clip_lo, clip_hi = cfg.output.clip_min, cfg.output.clip_max

    emb_v3 = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    emb_v4 = np.load(
        HERE / "features_cache" / "cnn_emb_effb0_2crop224.npy", allow_pickle=False
    )
    x = concat_multiscale(
        emb_v3,
        emb_v4,
        l2_norm=bool(RECIPE["l2_norm"]),
        include_temporal=bool(RECIPE["include_temporal"]),
    )
    print(f"multiscale features shape={x.shape}", flush=True)

    # 1. Honest held-out 80 + 4-fold rotation scores (for scores archive & manifest)
    train, test = heldout_split(items)
    folds = rotation_folds(items)
    oof = np.full(len(items), np.nan, dtype=np.float64)
    for k, (tr, te) in enumerate(folds):
        br_k = fit_linear_branch(
            x[tr],
            y[tr],
            [src[int(i)] for i in tr],
            scaler_kind=str(RECIPE["scaler_kind"]),
            source_balanced=bool(RECIPE["source_balanced"]),
            calibrate=True,
            seed=k,
        )
        oof[te] = np.clip(br_k.predict(x[te], calibrate=True), clip_lo, clip_hi)

    br_h = fit_linear_branch(
        x[train],
        y[train],
        [src[int(i)] for i in train],
        scaler_kind=str(RECIPE["scaler_kind"]),
        source_balanced=bool(RECIPE["source_balanced"]),
        calibrate=True,
        seed=0,
    )
    held = np.clip(br_h.predict(x[test], calibrate=True), clip_lo, clip_hi)
    save_scores(HERE / "work" / "scores" / "cnn_v5_multiscale.npz", keys, held, oof)

    fold_auc = [float(roc_auc_score(y[te], oof[te])) for _, te in folds]
    fold_acc = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    om = compute_metrics(y, oof)
    hm = compute_metrics(y[test], held)
    print(
        f"4-fold rotation: AUC={np.mean(fold_auc):.3f}±{np.std(fold_auc):.3f} | {om.fmt()}",
        flush=True,
    )
    print(f"Held-out 80:     {hm.fmt()}", flush=True)

    # 2. Choose thresholds from rotation OOF only, then fit final model on all 312 videos
    low, high, unc = choose_thresholds(oof, y, (cfg.verdict.low, cfg.verdict.high))
    branch = fit_linear_branch(
        x,
        y,
        src,
        scaler_kind=str(RECIPE["scaler_kind"]),
        source_balanced=bool(RECIPE["source_balanced"]),
        calibrate=True,
        seed=0,
    )
    gid = np.unique(src, return_inverse=True)[1].astype(int)
    auc_p, auc_lo, auc_hi = bootstrap_ci(
        y, oof, safe_auc, cfg.rigor.n_bootstrap, cfg.cv.seed, gid
    )
    wsha = sha256_file(HERE / "models" / "pretrained" / WEIGHTS)
    nov_cut = cross_source_novelty_cut(x, src, percentile=5.0)
    print(f"cross-source novelty cut (p5): {nov_cut:.3f}", flush=True)
    manifest = {
        "model_name": "efficientnet_b0_multiscale (160px + 2-crop 224px) + logistic",
        "kind": "cnn_embedding",
        "backbone": WEIGHTS,
        "backbone_sha256": wsha,
        "frames": 16,
        "frame_size": 160,
        "crop_size": 224,
        "novelty_cut": nov_cut,
        "recipe": RECIPE,
        "thresholds": {"low": low, "high": high, "share_uncertain": unc},
        "clip": [clip_lo, clip_hi],
        "trained_on": {
            "videos": len(items),
            "real": int((y == 0).sum()),
            "ai": int((y == 1).sum()),
            "sources": len(set(src)),
        },
        "n_videos": len(items),
        "n_groups": len(set(src)),
        "selection_reason": (
            "Concatenates global 160 px and aspect-preserving 2-crop 224 px frozen "
            "EfficientNet-B0 embeddings, scored by source-balanced logistic regression "
            "with inner-CV regularization and Platt calibration. Beat v3 (0.958 -> 0.970 "
            "rotation AUC, 0.106 -> 0.090 OOF Brier, 0.738 -> 0.875 held-out acc)."
        ),
        "comparison": COMPARISON,
        "metrics": {
            "nested_auc": {"point": auc_p, "ci95": [auc_lo, auc_hi]},
            "rotation_auc_mean": float(np.mean(fold_auc)),
            "rotation_auc_std": float(np.std(fold_auc)),
            "rotation_auc_per_fold": fold_auc,
            "rotation_acc_at_0.5_mean": float(np.mean(fold_acc)),
            "rotation_acc_per_fold": fold_acc,
            "oof_brier": om.brier,
            "oof_logloss": om.logloss,
            "heldout_80_auc": hm.auc,
            "heldout_80_acc": hm.acc,
            "heldout_80_brier": hm.brier,
            "note": "leave-one-real-source-out out-of-fold scores; folds are spread across sources, not a CI",
        },
    }
    reg = ModelRegistry(HERE / "models")
    version = save_cnn(reg, branch, x, manifest)
    reg.set_current(
        version,
        "promote multiscale concat v3+v4 (beats v3 on rotation AUC, Brier, and held-out)",
    )
    print(
        f"saved & promoted {version} (previous version preserved for rollback) "
        f"thresholds=({low:.2f}, {high:.2f}) uncertain={unc:.2f}",
        flush=True,
    )
    print("alpha", branch.best_alpha, "platt", branch.platt, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
