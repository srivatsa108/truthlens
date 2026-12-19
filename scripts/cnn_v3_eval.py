"""Honest ablation & evaluation for CNN v3 improvements (zero test peeking).

Step A: Run a controlled ablation STRICTLY inside the 232-video training split
        (3-fold leave-one-real-source-out rotation). TEST_SOURCES is NOT touched.
Step B: Compare candidates on training-side rotation AUC and calibration (Brier/bal acc).
Step C: Score each named variant + the winning variant ONCE on:
        - the fixed 80 held-out videos (TEST_SOURCES)
        - the full 4-fold rotation (rotation_folds(items))
        and save the winner's scores to work/scores/cnn_v3.npz (and forensic_v3.npz).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.forensics import extract_forensic_vector
from truthlens.cnn.frames import load_or_extract, source_group
from truthlens.cnn.v3 import (
    compute_metrics,
    fit_linear_branch,
    fit_score_fusion,
    inner_source_splits,
    pool_embeddings,
    predict_score_fusion,
)
from truthlens.domain.interfaces import LabeledVideo
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    sources_of,
    summarize,
)
from truthlens.modeling.cv import mean_std, safe_auc
from truthlens.modeling.dataset import item_key

HERE = Path(__file__).resolve().parents[1]
DATA = HERE.parent / "data"
N, SIZE = 16, 160
CLIP_LO, CLIP_HI = 0.02, 0.98


@dataclass(frozen=True)
class VariantSpec:
    name: str
    kind: str  # "emb" | "forensic" | "concat"
    l2_norm: bool = True
    include_temporal: bool = False
    scaler_kind: str = "standard"
    source_balanced: bool = False
    calibrate: bool = True


VARIANTS: tuple[VariantSpec, ...] = (
    # Reference matching cnn_v2a setup (standard scaler, raw mean-pool, no src balance)
    VariantSpec(
        "v3_emb_std_cal",
        "emb",
        l2_norm=False,
        include_temporal=False,
        scaler_kind="standard",
        source_balanced=False,
        calibrate=True,
    ),
    VariantSpec(
        "v3_emb_l2_srcbal",
        "emb",
        l2_norm=True,
        include_temporal=False,
        scaler_kind="center_l2",
        source_balanced=True,
        calibrate=True,
    ),
    VariantSpec(
        "v3_emb_temporal_srcbal",
        "emb",
        l2_norm=True,
        include_temporal=True,
        scaler_kind="center_l2",
        source_balanced=True,
        calibrate=True,
    ),
    VariantSpec(
        "v3_forensic_srcbal",
        "forensic",
        scaler_kind="standard",
        source_balanced=True,
        calibrate=True,
    ),
    VariantSpec(
        "v3_emb_std_srcbal",
        "emb",
        l2_norm=True,
        include_temporal=False,
        scaler_kind="standard",
        source_balanced=True,
        calibrate=True,
    ),
)


def _load_or_build_forensics(items: list[LabeledVideo]) -> NDArray[np.float32]:
    dest = HERE / "features_cache" / "cnn_forensics_v3.npy"
    if dest.exists():
        arr = np.load(dest, allow_pickle=False)
        if arr.shape[0] == len(items):
            return np.asarray(arr, dtype=np.float32)
    fcache = HERE / "features_cache" / "cnn_frames"
    rows = [
        extract_forensic_vector(load_or_extract(fcache, it.path, N, SIZE))
        for it in items
    ]
    out = np.stack(rows).astype(np.float32)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest, out, allow_pickle=False)
    return out


def _features_for(
    spec: VariantSpec, emb: NDArray[np.float32], foren: NDArray[np.float32]
) -> NDArray[np.float64]:
    if spec.kind == "forensic":
        return foren.astype(np.float64)
    return pool_embeddings(
        emb, l2_norm=spec.l2_norm, include_temporal=spec.include_temporal
    )


def _eval_on_folds(
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    src: list[str],
    folds: list[tuple[NDArray[np.int_], NDArray[np.int_]]],
    spec: VariantSpec,
) -> tuple[NDArray[np.float64], float, float, list[float]]:
    oof = np.full(len(y), np.nan, dtype=np.float64)
    aucs: list[float] = []
    for k, (tr, te) in enumerate(folds):
        branch = fit_linear_branch(
            x[tr],
            y[tr],
            [src[int(i)] for i in tr],
            scaler_kind=spec.scaler_kind,
            source_balanced=spec.source_balanced,
            calibrate=spec.calibrate,
            seed=k,
        )
        p = np.clip(branch.predict(x[te], calibrate=spec.calibrate), CLIP_LO, CLIP_HI)
        oof[te] = p
        aucs.append(safe_auc(y[te], p))
    m, s = mean_std(aucs)
    return oof, m, s, aucs


def _nested_fusion_fit_predict(
    x_e_tr: NDArray[np.float64],
    x_f_tr: NDArray[np.float64],
    y_tr: NDArray[np.int_],
    g_tr: list[str],
    x_e_te: NDArray[np.float64],
    x_f_te: NDArray[np.float64],
    emb_spec: VariantSpec,
    for_spec: VariantSpec,
    seed: int,
) -> tuple[NDArray[np.float64], tuple[float, float, float]]:
    """Zero-leakage stacked fusion: inner OOF fitted strictly inside tr."""
    in_splits = inner_source_splits(y_tr, g_tr)
    p_e_oof = np.full(len(y_tr), np.nan, dtype=np.float64)
    p_f_oof = np.full(len(y_tr), np.nan, dtype=np.float64)
    for j, (itr, iva) in enumerate(in_splits):
        gi = [g_tr[int(i)] for i in itr]
        be = fit_linear_branch(
            x_e_tr[itr],
            y_tr[itr],
            gi,
            scaler_kind=emb_spec.scaler_kind,
            source_balanced=emb_spec.source_balanced,
            calibrate=emb_spec.calibrate,
            seed=seed + j,
        )
        bf = fit_linear_branch(
            x_f_tr[itr],
            y_tr[itr],
            gi,
            scaler_kind=for_spec.scaler_kind,
            source_balanced=for_spec.source_balanced,
            calibrate=for_spec.calibrate,
            seed=seed + j,
        )
        p_e_oof[iva] = np.clip(
            be.predict(x_e_tr[iva], calibrate=emb_spec.calibrate), CLIP_LO, CLIP_HI
        )
        p_f_oof[iva] = np.clip(
            bf.predict(x_f_tr[iva], calibrate=for_spec.calibrate), CLIP_LO, CLIP_HI
        )

    ok = np.isfinite(p_e_oof) & np.isfinite(p_f_oof)
    fus = fit_score_fusion(
        np.column_stack([p_e_oof[ok], p_f_oof[ok]]),
        y_tr[ok],
        [g_tr[int(i)] for i in np.where(ok)[0]],
        source_balanced=True,
        alpha=0.5,
    )
    be_full = fit_linear_branch(
        x_e_tr,
        y_tr,
        g_tr,
        scaler_kind=emb_spec.scaler_kind,
        source_balanced=emb_spec.source_balanced,
        calibrate=emb_spec.calibrate,
        seed=seed,
    )
    bf_full = fit_linear_branch(
        x_f_tr,
        y_tr,
        g_tr,
        scaler_kind=for_spec.scaler_kind,
        source_balanced=for_spec.source_balanced,
        calibrate=for_spec.calibrate,
        seed=seed,
    )
    pe_te = np.clip(
        be_full.predict(x_e_te, calibrate=emb_spec.calibrate), CLIP_LO, CLIP_HI
    )
    pf_te = np.clip(
        bf_full.predict(x_f_te, calibrate=for_spec.calibrate), CLIP_LO, CLIP_HI
    )
    p_out = np.clip(
        predict_score_fusion(fus, np.column_stack([pe_te, pf_te])), CLIP_LO, CLIP_HI
    )
    weights = (float(fus.coef_[0, 0]), float(fus.coef_[0, 1]), float(fus.intercept_[0]))
    return p_out, weights


def _print_sources(
    items: list[LabeledVideo], idx: NDArray[np.int_], p: NDArray[np.float64]
) -> None:
    sub = [items[int(i)] for i in idx]
    for s in sorted({source_group(i.name, i.label) for i in sub}):
        mask = np.array([source_group(i.name, i.label) == s for i in sub])
        print(
            f"    {s}: n={mask.sum()} mean={p[mask].mean():.3f} "
            f"min={p[mask].min():.3f} max={p[mask].max():.3f}",
            flush=True,
        )


def main() -> int:
    t0 = time.time()
    items = [
        LabeledVideo(p, p.name, 0)
        for p in sorted((DATA / "original_videos").glob("*.mp4"))
    ]
    items += [
        LabeledVideo(p, p.name, 1) for p in sorted((DATA / "fake_reels").glob("*.mp4"))
    ]
    y = labels_of(items)
    src = sources_of(items)
    keys = [item_key(i) for i in items]

    emb = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    foren = _load_or_build_forensics(items)
    print(
        f"loaded emb={emb.shape} forensics={foren.shape} in {time.time() - t0:.1f}s",
        flush=True,
    )

    train, test = heldout_split(items)
    tr_folds = rotation_folds(items, subset=train)
    full_folds = rotation_folds(items)

    # --- STEP A: Training-side-only CV (TEST_SOURCES completely untouched!) ---
    print(
        f"\n=== STEP A: Training-side {len(tr_folds)}-fold rotation CV "
        f"(train={len(train)}, TEST_SOURCES untouched) ===",
        flush=True,
    )
    tr_oofs: dict[str, NDArray[np.float64]] = {}
    tr_aucs: dict[str, tuple[float, float]] = {}
    for spec in VARIANTS:
        x = _features_for(spec, emb, foren)
        oof_tr, m, s, _ = _eval_on_folds(x, y, src, tr_folds, spec)
        tr_oofs[spec.name] = oof_tr
        tr_aucs[spec.name] = (m, s)
        met = compute_metrics(y[train], oof_tr[train])
        print(f"  {spec.name:26s} rot={m:.3f}±{s:.3f} | {met.fmt()}", flush=True)

    # Pick best embedding variant strictly by training-side rotation mean AUC
    emb_names = [s.name for s in VARIANTS if s.kind == "emb"]
    best_emb_name = max(emb_names, key=lambda n: tr_aucs[n][0])
    best_emb_spec = next(s for s in VARIANTS if s.name == best_emb_name)
    foren_spec = next(s for s in VARIANTS if s.kind == "forensic")
    print(
        f"\n  -> Selected embedding variant (by train-side CV only): {best_emb_name} "
        f"(rot={tr_aucs[best_emb_name][0]:.3f}±{tr_aucs[best_emb_name][1]:.3f})",
        flush=True,
    )

    # Also test strictly nested late fusion (best_emb + forensic) inside train-side rotation
    x_best = _features_for(best_emb_spec, emb, foren)
    x_for = _features_for(foren_spec, emb, foren)
    fus_tr_oof = np.full(len(y), np.nan, dtype=np.float64)
    fus_tr_aucs: list[float] = []
    for k, (tr, te) in enumerate(tr_folds):
        pf, _ = _nested_fusion_fit_predict(
            x_best[tr],
            x_for[tr],
            y[tr],
            [src[int(i)] for i in tr],
            x_best[te],
            x_for[te],
            best_emb_spec,
            foren_spec,
            seed=k,
        )
        fus_tr_oof[te] = pf
        fus_tr_aucs.append(safe_auc(y[te], pf))
    fm, fs = mean_std(fus_tr_aucs)
    fmet = compute_metrics(y[train], fus_tr_oof[train])
    print(
        f"  {'v3_fusion(best_emb+for)':26s} rot={fm:.3f}±{fs:.3f} | {fmet.fmt()}",
        flush=True,
    )

    # --- STEP B: Final honest scoring on fixed TEST_SOURCES + full 4-fold rotation ---
    print(
        "\n=== STEP B: Honest final evaluation (TEST_SOURCES + full 4-fold rotation) ===",
        flush=True,
    )
    to_report = [
        best_emb_spec,
        foren_spec,
        next(s for s in VARIANTS if s.name == "v3_emb_std_cal"),
    ]
    seen: set[str] = set()
    full_oofs: dict[str, NDArray[np.float64]] = {}
    held_preds: dict[str, NDArray[np.float64]] = {}

    for spec in to_report:
        if spec.name in seen:
            continue
        seen.add(spec.name)
        x = _features_for(spec, emb, foren)
        oof_full, _, _, _ = _eval_on_folds(x, y, src, full_folds, spec)
        br_h = fit_linear_branch(
            x[train],
            y[train],
            [src[int(i)] for i in train],
            scaler_kind=spec.scaler_kind,
            source_balanced=spec.source_balanced,
            calibrate=spec.calibrate,
            seed=0,
        )
        held = np.clip(
            br_h.predict(x[test], calibrate=spec.calibrate), CLIP_LO, CLIP_HI
        )
        full_oofs[spec.name] = oof_full
        held_preds[spec.name] = held
        rep = summarize(y, held, test, oof_full, full_folds)
        hmet = compute_metrics(y[test], held)
        omet = compute_metrics(y, oof_full)
        print(f"\n[{spec.name}]", flush=True)
        print(f"  Held-out 80: {hmet.fmt()}", flush=True)
        _print_sources(items, test, held)
        print(
            f"  Rotation 4f: AUC={rep.rotation_mean:.3f}±{rep.rotation_std:.3f} "
            f"folds={[round(a, 3) for a in rep.fold_aucs]}",
            flush=True,
        )
        print(f"  OOF overall: {omet.fmt()}", flush=True)
        print(
            f"  best_alpha={br_h.best_alpha} inner_auc={br_h.inner_auc:.3f} platt={br_h.platt}",
            flush=True,
        )
        if spec.name == best_emb_name:
            save_scores(HERE / "work" / "scores" / "cnn_v3.npz", keys, held, oof_full)
        if spec.name == foren_spec.name:
            save_scores(
                HERE / "work" / "scores" / "forensic_v3.npz", keys, held, oof_full
            )

    # Full strictly-nested evaluation of fusion (best_emb + forensic)
    held_fus, w_fus = _nested_fusion_fit_predict(
        x_best[train],
        x_for[train],
        y[train],
        [src[int(i)] for i in train],
        x_best[test],
        x_for[test],
        best_emb_spec,
        foren_spec,
        seed=0,
    )
    oof_fus = np.full(len(y), np.nan, dtype=np.float64)
    for k, (tr, te) in enumerate(full_folds):
        pk, _ = _nested_fusion_fit_predict(
            x_best[tr],
            x_for[tr],
            y[tr],
            [src[int(i)] for i in tr],
            x_best[te],
            x_for[te],
            best_emb_spec,
            foren_spec,
            seed=k,
        )
        oof_fus[te] = pk

    rep_f = summarize(y, held_fus, test, oof_fus, full_folds)
    print("\n[v3_fusion(best_emb+forensic)]", flush=True)
    print(f"  Held-out 80: {compute_metrics(y[test], held_fus).fmt()}", flush=True)
    _print_sources(items, test, held_fus)
    print(
        f"  Rotation 4f: AUC={rep_f.rotation_mean:.3f}±{rep_f.rotation_std:.3f} "
        f"folds={[round(a, 3) for a in rep_f.fold_aucs]}",
        flush=True,
    )
    print(f"  OOF overall: {compute_metrics(y, oof_fus).fmt()}", flush=True)
    print(
        f"  fusion weights (emb, forensic, intercept) = "
        f"({w_fus[0]:.3f}, {w_fus[1]:.3f}, {w_fus[2]:.3f})",
        flush=True,
    )
    save_scores(HERE / "work" / "scores" / "fusion_v3.npz", keys, held_fus, oof_fus)
    return 0


if __name__ == "__main__":
    sys.exit(main())
