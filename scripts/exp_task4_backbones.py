"""Task 4: Export complete Task 4 backbone benchmark JSON from cached embeddings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.detector import concat_multiscale
from truthlens.cnn.v3 import (
    compute_metrics,
    fit_linear_branch,
    logit,
    pool_embeddings,
    sigmoid,
)
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    sources_of,
)
from truthlens.modeling.cv import mean_std, safe_auc

HERE = Path(__file__).resolve().parents[1]
ECACHE = HERE / "features_cache"
CLIP_LO, CLIP_HI = 0.02, 0.98


def _record(
    y: NDArray[np.int_],
    test: NDArray[np.int_],
    folds: list[tuple[NDArray[np.int_], NDArray[np.int_]]],
    held: NDArray[np.float64],
    oof: NDArray[np.float64],
    notes: str,
) -> dict[str, object]:
    rot_aucs = [safe_auc(y[te], oof[te]) for _, te in folds]
    rot_accs = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    m_auc, s_auc = mean_std(rot_aucs)
    om = compute_metrics(y, oof)
    hm = compute_metrics(y[test], held)
    return {
        "heldout_auc": round(hm.auc, 4),
        "heldout_acc": round(hm.acc, 4),
        "rotation_aucs": [round(a, 4) for a in rot_aucs],
        "rotation_mean": round(m_auc, 4),
        "rotation_std": round(s_auc, 4),
        "rotation_accs": [round(a, 4) for a in rot_accs],
        "oof_brier": round(om.brier, 4),
        "notes": notes,
    }


def _eval(
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    src: list[str],
    train: NDArray[np.int_],
    test: NDArray[np.int_],
    folds: list[tuple[NDArray[np.int_], NDArray[np.int_]]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(folds):
        br = fit_linear_branch(
            x[tr],
            y[tr],
            [src[int(i)] for i in tr],
            source_balanced=True,
            calibrate=True,
            seed=k,
        )
        oof[te] = np.clip(br.predict(x[te], calibrate=True), CLIP_LO, CLIP_HI)
    br_h = fit_linear_branch(
        x[train],
        y[train],
        [src[int(i)] for i in train],
        source_balanced=True,
        calibrate=True,
        seed=0,
    )
    held = np.clip(br_h.predict(x[test], calibrate=True), CLIP_LO, CLIP_HI)
    return held, oof


def main() -> int:
    items = load_items(HERE.parent / "data", load_config())
    y, src = labels_of(items), sources_of(items)
    train, test = heldout_split(items)
    folds = rotation_folds(items)

    e_v3 = np.load(ECACHE / "cnn_emb_effb0.npy", allow_pickle=False)
    e_v4 = np.load(ECACHE / "cnn_emb_effb0_2crop224.npy", allow_pickle=False)
    x_v0003 = concat_multiscale(e_v3, e_v4, l2_norm=True)
    x_cn = pool_embeddings(
        np.load(ECACHE / "cnn_emb_convnext_tiny_224.npy", allow_pickle=False),
        l2_norm=True,
    )
    x_sw = pool_embeddings(
        np.load(ECACHE / "cnn_emb_swin_t_224.npy", allow_pickle=False),
        l2_norm=True,
    )
    x_vi = pool_embeddings(
        np.load(ECACHE / "cnn_emb_vit_b_16_224.npy", allow_pickle=False),
        l2_norm=True,
    )

    preds: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    out: dict[str, dict[str, object]] = {}
    for key, x, note in [
        ("v0003_effnet", x_v0003, "Shipped EfficientNet-B0 160px + 2-crop 224px"),
        ("convnext_tiny", x_cn, "Frozen ConvNeXt-Tiny IM1K V1 (224px)"),
        ("swin_t", x_sw, "Frozen Swin-T IM1K V1 (224px)"),
        ("vit_b_16", x_vi, "Frozen ViT-B/16 IM1K V1 (224px)"),
        (
            "concat_v0003_convnext",
            np.concatenate([x_v0003, x_cn], axis=1),
            "Concatenated EfficientNet-B0 multiscale + ConvNeXt-Tiny",
        ),
        (
            "concat_v0003_swin_t",
            np.concatenate([x_v0003, x_sw], axis=1),
            "Concatenated EfficientNet-B0 multiscale + Swin-T",
        ),
        (
            "concat_v0003_vit_b_16",
            np.concatenate([x_v0003, x_vi], axis=1),
            "Concatenated EfficientNet-B0 multiscale + ViT-B/16",
        ),
        (
            "concat_all_4",
            np.concatenate([x_v0003, x_cn, x_sw, x_vi], axis=1),
            "Concatenated all 4 frozen backbones",
        ),
    ]:
        h, o = _eval(x, y, src, train, test, folds)
        preds[key] = (h, o)
        out[key] = _record(y, test, folds, h, o, note)

    for key, names, note in [
        (
            "logit_avg_v0003_convnext",
            ["v0003_effnet", "convnext_tiny"],
            "Equal-weight logit average: v0003 + ConvNeXt-Tiny",
        ),
        (
            "logit_avg_v0003_vit_b_16",
            ["v0003_effnet", "vit_b_16"],
            "Equal-weight logit average: v0003 + ViT-B/16",
        ),
        (
            "logit_avg_all_4",
            ["v0003_effnet", "convnext_tiny", "swin_t", "vit_b_16"],
            "Equal-weight logit average: all 4 backbones",
        ),
    ]:
        h = np.clip(
            sigmoid(np.mean([logit(preds[n][0]) for n in names], axis=0)),
            CLIP_LO,
            CLIP_HI,
        )
        o = np.clip(
            sigmoid(np.mean([logit(preds[n][1]) for n in names], axis=0)),
            CLIP_LO,
            CLIP_HI,
        )
        out[key] = _record(y, test, folds, h, o, note)

    ref = out["v0003_effnet"]
    ref_rot = float(ref["rotation_mean"])  # type: ignore[arg-type]
    ref_acc = float(ref["heldout_acc"])  # type: ignore[arg-type]
    ref_min = min(ref["rotation_aucs"])  # type: ignore[type-var]
    for k, r in out.items():
        if k == "v0003_effnet":
            r["verdict"] = "BASELINE"
            continue
        beats = (
            float(r["rotation_mean"]) > ref_rot  # type: ignore[arg-type]
            and float(r["heldout_acc"]) > ref_acc  # type: ignore[arg-type]
            and min(r["rotation_aucs"]) >= ref_min  # type: ignore[type-var]
        )
        r["verdict"] = "KEEP" if beats else "REJECT (rule 6)"
        print(
            f"  {k:26s} | heldAUC={r['heldout_auc']:.3f} heldAcc={r['heldout_acc']:.3f} "
            f"| rot={r['rotation_mean']:.3f}±{r['rotation_std']:.3f} min={min(r['rotation_aucs']):.3f} "  # type: ignore[arg-type]
            f"| brier={r['oof_brier']:.3f} | {r['verdict']}"
        )

    dest = HERE / "reports" / "exp_task4_backbones.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"saved {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
