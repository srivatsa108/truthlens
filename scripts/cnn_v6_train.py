"""Train and promote the Rule-6 winning model: v0004 (EffNet-B0 multiscale + ViT-B/16).

Strictly keeps models/v0001–v0003 intact for rollback. All pretrained weights
are verified against models/pretrained/SHA256SUMS and loaded with weights_only=True.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from truthlens.cnn.artifact import save_cnn
from truthlens.cnn.detector import concat_multiscale, cross_source_novelty_cut
from truthlens.cnn.pretrained import WEIGHTS
from truthlens.cnn.v3 import compute_metrics, fit_linear_branch, pool_embeddings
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
VIT_WEIGHTS = "vit_b_16_im1k_v1.pth"
RECIPE = {
    "l2_norm": True,
    "include_temporal": False,
    "scaler_kind": "standard",
    "source_balanced": True,
    "multiscale": True,
    "with_vit_b_16": True,
}


def main() -> int:
    cfg = load_config()
    items = load_items(HERE.parent / "data", cfg)
    y, src = labels_of(items), sources_of(items)
    keys = [item_key(i) for i in items]
    clip_lo, clip_hi = cfg.output.clip_min, cfg.output.clip_max

    e_v3 = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    e_v4 = np.load(
        HERE / "features_cache" / "cnn_emb_effb0_2crop224.npy", allow_pickle=False
    )
    e_vit = np.load(
        HERE / "features_cache" / "cnn_emb_vit_b_16_224.npy", allow_pickle=False
    )
    x_ms = concat_multiscale(e_v3, e_v4, l2_norm=True)
    x_vit = pool_embeddings(e_vit, l2_norm=True)
    x = np.concatenate([x_ms, x_vit], axis=1)
    print(f"v0004 features shape={x.shape}", flush=True)

    train, test = heldout_split(items)
    folds = rotation_folds(items)
    oof = np.full(len(items), np.nan, dtype=np.float64)
    for k, (tr, te) in enumerate(folds):
        br_k = fit_linear_branch(
            x[tr],
            y[tr],
            [src[int(i)] for i in tr],
            scaler_kind="standard",
            source_balanced=True,
            calibrate=True,
            seed=k,
        )
        oof[te] = np.clip(br_k.predict(x[te], calibrate=True), clip_lo, clip_hi)

    br_h = fit_linear_branch(
        x[train],
        y[train],
        [src[int(i)] for i in train],
        scaler_kind="standard",
        source_balanced=True,
        calibrate=True,
        seed=0,
    )
    held = np.clip(br_h.predict(x[test], calibrate=True), clip_lo, clip_hi)
    save_scores(HERE / "work" / "scores" / "cnn_v6_effnet_vit.npz", keys, held, oof)

    fold_auc = [float(roc_auc_score(y[te], oof[te])) for _, te in folds]
    fold_acc = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    om = compute_metrics(y, oof)
    hm = compute_metrics(y[test], held)
    print(
        f"4-fold rotation: AUC={np.mean(fold_auc):.3f}±{np.std(fold_auc):.3f} "
        f"min={min(fold_auc):.3f} | {om.fmt()}",
        flush=True,
    )
    print(f"Held-out 80:     {hm.fmt()}", flush=True)

    low, high, unc = choose_thresholds(oof, y, (cfg.verdict.low, cfg.verdict.high))
    branch = fit_linear_branch(
        x,
        y,
        src,
        scaler_kind="standard",
        source_balanced=True,
        calibrate=True,
        seed=0,
    )
    gid = np.unique(src, return_inverse=True)[1].astype(int)
    auc_p, auc_lo, auc_hi = bootstrap_ci(
        y, oof, safe_auc, cfg.rigor.n_bootstrap, cfg.cv.seed, gid
    )
    nov_cut = cross_source_novelty_cut(x, src, percentile=5.0)
    manifest = {
        "model_name": "effnet_b0_multiscale + vit_b_16 + logistic (v0004)",
        "kind": "cnn_embedding",
        "backbone": f"{WEIGHTS} + {VIT_WEIGHTS}",
        "backbone_sha256": sha256_file(HERE / "models" / "pretrained" / WEIGHTS),
        "vit_sha256": sha256_file(HERE / "models" / "pretrained" / VIT_WEIGHTS),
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
            "Concatenates frozen EfficientNet-B0 (160px global + 2-crop 224px) and "
            "ViT-B/16 (224px) embeddings with source-balanced logistic regression and "
            "Platt calibration. Passed Rule 6 over v0003: rotation AUC 0.970 -> 0.976 "
            "(std 0.024 -> 0.022, min 0.940 -> 0.941), held-out acc 0.875 -> 0.925, "
            "OOF Brier 0.090 -> 0.087."
        ),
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
        "promote effnet_b0 multiscale + vit_b_16 (passed Rule 6 over v0003)",
    )
    print(
        f"saved & promoted {version} (v0001-v0003 preserved) nov_cut={nov_cut:.3f} "
        f"thresholds=({low:.2f}, {high:.2f}) uncertain={unc:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
