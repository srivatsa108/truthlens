"""Task 2: Fusion retry — Baseline A (Logistic Regression, scaled) + v0003.

Strictly uses data/ only (never testdata/), fixed held-out 80 (TEST_SOURCES) and
4-fold leave-one-real-source-out rotation from src/truthlens/evaluation/splits.py.
Inner CV selects regularization and fits the logistic stacker with zero leakage.
Saves reports/exp_task2_fusion_logistic.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from truthlens.cnn.detector import concat_multiscale
from truthlens.cnn.v3 import (
    ALPHA_GRID,
    FittedLinearBranch,
    compute_metrics,
    fit_linear_branch,
    fit_platt,
    fit_score_fusion,
    inner_source_splits,
    predict_score_fusion,
    source_balanced_weights,
)
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    sources_of,
)
from truthlens.modeling.cv import mean_std, safe_auc
from truthlens.modeling.dataset import item_key

HERE = Path(__file__).resolve().parents[1]
CLIP_LO, CLIP_HI = 0.02, 0.98


def _fit_hc_logistic(
    x_tr: NDArray[np.float64],
    y_tr: NDArray[np.int_],
    g_tr: list[str],
    *,
    source_balanced: bool = False,
    seed: int = 0,
) -> FittedLinearBranch:
    """Standard-scaled LogisticRegression on 32 hand-crafted features with inner CV."""
    splits = inner_source_splits(y_tr, g_tr)
    best_alpha = 1.0
    best_auc = -1.0
    best_oof = np.full(len(y_tr), np.nan, dtype=np.float64)

    for alpha in ALPHA_GRID:
        oof = np.full(len(y_tr), np.nan, dtype=np.float64)
        aucs: list[float] = []
        for itr, iva in splits:
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            alpha=alpha, max_iter=2000, random_state=seed
                        ),
                    ),
                ]
            )
            if source_balanced:
                sw = source_balanced_weights(
                    [g_tr[int(i)] for i in itr], y_tr[itr]
                )
                pipe.fit(x_tr[itr], y_tr[itr], clf__sample_weight=sw)
            else:
                pipe.fit(x_tr[itr], y_tr[itr])
            p_va = np.asarray(pipe.predict_proba(x_tr[iva])[:, 1], dtype=np.float64)
            oof[iva] = p_va
            aucs.append(safe_auc(y_tr[iva], p_va))
        if aucs and float(np.mean(aucs)) > best_auc:
            best_auc = float(np.mean(aucs))
            best_alpha = alpha
            best_oof = oof

    final_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(alpha=best_alpha, max_iter=2000, random_state=seed),
            ),
        ]
    )
    sw_full = source_balanced_weights(g_tr, y_tr) if source_balanced else None
    if sw_full is not None:
        final_pipe.fit(x_tr, y_tr, clf__sample_weight=sw_full)
    else:
        final_pipe.fit(x_tr, y_tr)
    platt = (
        fit_platt(best_oof, y_tr, sample_weight=sw_full)
        if np.isfinite(best_oof).sum() >= 20
        else None
    )
    return FittedLinearBranch(
        pipe=final_pipe, best_alpha=best_alpha, inner_auc=best_auc, platt=platt
    )


def _nested_stack(
    x_cnn_tr: NDArray[np.float64],
    x_hc_tr: NDArray[np.float64],
    y_tr: NDArray[np.int_],
    g_tr: list[str],
    x_cnn_te: NDArray[np.float64],
    x_hc_te: NDArray[np.float64],
    *,
    hc_srcbal: bool,
    seed: int,
) -> tuple[NDArray[np.float64], tuple[float, float, float]]:
    """Zero-leakage logistic stacker fitted strictly on inner OOF scores."""
    in_splits = inner_source_splits(y_tr, g_tr)
    p_c_oof = np.full(len(y_tr), np.nan, dtype=np.float64)
    p_h_oof = np.full(len(y_tr), np.nan, dtype=np.float64)
    for j, (itr, iva) in enumerate(in_splits):
        gi = [g_tr[int(i)] for i in itr]
        bc = fit_linear_branch(
            x_cnn_tr[itr],
            y_tr[itr],
            gi,
            source_balanced=True,
            calibrate=True,
            seed=seed + j,
        )
        bh = _fit_hc_logistic(
            x_hc_tr[itr],
            y_tr[itr],
            gi,
            source_balanced=hc_srcbal,
            seed=seed + j,
        )
        p_c_oof[iva] = np.clip(bc.predict(x_cnn_tr[iva], calibrate=True), CLIP_LO, CLIP_HI)
        p_h_oof[iva] = np.clip(bh.predict(x_hc_tr[iva], calibrate=True), CLIP_LO, CLIP_HI)

    ok = np.isfinite(p_c_oof) & np.isfinite(p_h_oof)
    fus = fit_score_fusion(
        np.column_stack([p_c_oof[ok], p_h_oof[ok]]),
        y_tr[ok],
        [g_tr[int(i)] for i in np.where(ok)[0]],
        source_balanced=True,
        alpha=0.5,
    )
    bc_full = fit_linear_branch(
        x_cnn_tr, y_tr, g_tr, source_balanced=True, calibrate=True, seed=seed
    )
    bh_full = _fit_hc_logistic(
        x_hc_tr, y_tr, g_tr, source_balanced=hc_srcbal, seed=seed
    )
    pc_te = np.clip(bc_full.predict(x_cnn_te, calibrate=True), CLIP_LO, CLIP_HI)
    ph_te = np.clip(bh_full.predict(x_hc_te, calibrate=True), CLIP_LO, CLIP_HI)
    p_out = np.clip(
        predict_score_fusion(fus, np.column_stack([pc_te, ph_te])), CLIP_LO, CLIP_HI
    )
    return p_out, (
        float(fus.coef_[0, 0]),
        float(fus.coef_[0, 1]),
        float(fus.intercept_[0]),
    )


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


def main() -> int:
    cfg = load_config()
    items = load_items(HERE.parent / "data", cfg)
    y, src = labels_of(items), sources_of(items)
    keys = [item_key(i) for i in items]
    train, test = heldout_split(items)
    folds = rotation_folds(items)

    df = pd.read_csv(HERE / "work" / "features.csv").set_index("key")
    feat_cols = [
        c
        for c in df.columns
        if c not in {"name", "label"} and not c.startswith("metadata.")
    ]
    x_hc = df.loc[keys, feat_cols].to_numpy(dtype=np.float64)
    emb_v3 = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    emb_v4 = np.load(
        HERE / "features_cache" / "cnn_emb_effb0_2crop224.npy", allow_pickle=False
    )
    x_cnn = concat_multiscale(emb_v3, emb_v4, l2_norm=True, include_temporal=False)
    print(f"x_cnn={x_cnn.shape}, x_hc={x_hc.shape}", flush=True)

    report: dict[str, dict[str, object]] = {}

    # 1. Reference v0003
    oof_c = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(folds):
        bc = fit_linear_branch(
            x_cnn[tr],
            y[tr],
            [src[int(i)] for i in tr],
            source_balanced=True,
            calibrate=True,
            seed=k,
        )
        oof_c[te] = np.clip(bc.predict(x_cnn[te], calibrate=True), CLIP_LO, CLIP_HI)
    bc_h = fit_linear_branch(
        x_cnn[train],
        y[train],
        [src[int(i)] for i in train],
        source_balanced=True,
        calibrate=True,
        seed=0,
    )
    held_c = np.clip(bc_h.predict(x_cnn[test], calibrate=True), CLIP_LO, CLIP_HI)
    report["v0003_ref"] = _record(
        y, test, folds, held_c, oof_c, "Shipped multiscale EfficientNet-B0 baseline"
    )
    ref_rot = float(report["v0003_ref"]["rotation_mean"])  # type: ignore[arg-type]
    ref_acc = float(report["v0003_ref"]["heldout_acc"])  # type: ignore[arg-type]
    ref_min = min(report["v0003_ref"]["rotation_aucs"])  # type: ignore[type-var]

    # 2. Logistic-A (unweighted & source-balanced, both calibrated with inner CV)
    for tag, srcbal in [
        ("logistic_a_std", False),
        ("logistic_a_srcbal", True),
    ]:
        oof_h = np.full(len(y), np.nan)
        for k, (tr, te) in enumerate(folds):
            bh = _fit_hc_logistic(
                x_hc[tr],
                y[tr],
                [src[int(i)] for i in tr],
                source_balanced=srcbal,
                seed=k,
            )
            oof_h[te] = np.clip(bh.predict(x_hc[te], calibrate=True), CLIP_LO, CLIP_HI)
        bh_h = _fit_hc_logistic(
            x_hc[train],
            y[train],
            [src[int(i)] for i in train],
            source_balanced=srcbal,
            seed=0,
        )
        held_h = np.clip(bh_h.predict(x_hc[test], calibrate=True), CLIP_LO, CLIP_HI)
        report[tag] = _record(
            y,
            test,
            folds,
            held_h,
            oof_h,
            f"32 hand-crafted features, LogisticRegression, inner-CV alpha={bh_h.best_alpha}, Platt calibrated, srcbal={srcbal}",
        )

    # 3. Strictly nested logistic stacker: v0003 + logistic-A
    for tag, srcbal in [
        ("stack_v0003_logistic_a", False),
        ("stack_v0003_logistic_a_srcbal", True),
    ]:
        oof_s = np.full(len(y), np.nan)
        for k, (tr, te) in enumerate(folds):
            ps, _ = _nested_stack(
                x_cnn[tr],
                x_hc[tr],
                y[tr],
                [src[int(i)] for i in tr],
                x_cnn[te],
                x_hc[te],
                hc_srcbal=srcbal,
                seed=k,
            )
            oof_s[te] = ps
        held_s, w_h = _nested_stack(
            x_cnn[train],
            x_hc[train],
            y[train],
            [src[int(i)] for i in train],
            x_cnn[test],
            x_hc[test],
            hc_srcbal=srcbal,
            seed=0,
        )
        rec = _record(
            y,
            test,
            folds,
            held_s,
            oof_s,
            f"Nested logistic stacker on inner OOF; weights(cnn, hc, b)=({w_h[0]:.3f}, {w_h[1]:.3f}, {w_h[2]:.3f})",
        )
        beats = (
            float(rec["rotation_mean"]) > ref_rot  # type: ignore[arg-type]
            and float(rec["heldout_acc"]) > ref_acc  # type: ignore[arg-type]
            and min(rec["rotation_aucs"]) >= ref_min  # type: ignore[type-var]
        )
        rec["verdict"] = "KEEP" if beats else "REJECT (rule 6)"
        report[tag] = rec
        if beats:
            save_scores(HERE / "work" / "scores" / f"{tag}.npz", keys, held_s, oof_s)

    out_path = HERE / "reports" / "exp_task2_fusion_logistic.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== Task 2 results ===")
    for k, v in report.items():
        print(
            f"  {k:32s} | heldAUC={v['heldout_auc']:.3f} heldAcc={v['heldout_acc']:.3f} "
            f"| rot={v['rotation_mean']:.3f}±{v['rotation_std']:.3f} min={min(v['rotation_aucs']):.3f} "  # type: ignore[arg-type]
            f"| oofBrier={v['oof_brier']:.3f} | {v.get('verdict', '-')}"
        )
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
