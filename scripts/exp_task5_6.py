"""Task 5 & Task 6: (5) 32 frames + hflip TTA, and (6) Haar face-region check.

Uses data/ only (never testdata/), bundled OpenCV Haar cascade (no extra download),
and frozen EfficientNet-B0 weights (SHA-256 verified).
Saves reports/exp_task5_stability.json and reports/exp_task6_face_region.json.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.detector import concat_multiscale
from truthlens.cnn.frames import read_frames
from truthlens.cnn.pretrained import FrameEmbedder
from truthlens.cnn.training import device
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
_CASCADE = (
    cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if hasattr(cv2, "CascadeClassifier")
    and hasattr(cv2, "data")
    and hasattr(cv2.data, "haarcascades")
    else None
)


def _score(
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    src: list[str],
    train: NDArray[np.int_],
    test: NDArray[np.int_],
    folds: list[tuple[NDArray[np.int_], NDArray[np.int_]]],
    notes: str,
) -> tuple[dict[str, object], NDArray[np.float64], NDArray[np.float64]]:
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
    rot_aucs = [safe_auc(y[te], oof[te]) for _, te in folds]
    rot_accs = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    m, s = mean_std(rot_aucs)
    om = compute_metrics(y, oof)
    hm = compute_metrics(y[test], held)
    rec: dict[str, object] = {
        "heldout_auc": round(hm.auc, 4),
        "heldout_acc": round(hm.acc, 4),
        "rotation_aucs": [round(a, 4) for a in rot_aucs],
        "rotation_mean": round(m, 4),
        "rotation_std": round(s, 4),
        "rotation_accs": [round(a, 4) for a in rot_accs],
        "oof_brier": round(om.brier, 4),
        "notes": notes,
    }
    return rec, held, oof


def _face_crops_for_video(path: Path) -> tuple[NDArray[np.uint8], float]:
    assert _CASCADE is not None
    frames = read_frames(path, 16, 320)
    crops: list[NDArray[np.uint8]] = []
    found = 0
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        faces = _CASCADE.detectMultiScale(
            g, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32)
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
            pad = int(0.25 * max(w, h))
            x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
            x1, y1 = min(f.shape[1], int(x + w) + pad), min(f.shape[0], int(y + h) + pad)
            crops.append(cv2.resize(f[y0:y1, x0:x1], (160, 160), interpolation=cv2.INTER_AREA))
            found += 1
        else:
            # Fallback: centre square crop when no face detected
            s = min(f.shape[0], f.shape[1]) // 2
            cy, cx = f.shape[0] // 2, f.shape[1] // 2
            crops.append(
                cv2.resize(
                    f[cy - s // 2 : cy + s // 2, cx - s // 2 : cx + s // 2],
                    (160, 160),
                    interpolation=cv2.INTER_AREA,
                )
            )
    return np.stack(crops).astype(np.uint8), found / len(frames)


def main() -> int:
    t0 = time.time()
    items = load_items(HERE.parent / "data", load_config())
    y, src = labels_of(items), sources_of(items)
    train, test = heldout_split(items)
    folds = rotation_folds(items)
    embedder = FrameEmbedder(HERE / "models" / "pretrained", device())

    # --- Task 5: 32 frames & hflip TTA ---
    print("=== Task 5: 32 frames + hflip TTA ===", flush=True)
    e32_path = ECACHE / "cnn_emb_effb0_32fr.npy"
    e32f_path = ECACHE / "cnn_emb_effb0_32fr_tta.npy"
    if e32_path.exists() and e32f_path.exists():
        e32 = np.load(e32_path, allow_pickle=False)
        e32_tta = np.load(e32f_path, allow_pickle=False)
    else:
        rows32: list[NDArray[np.float32]] = []
        rows32_tta: list[NDArray[np.float32]] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for k, fr in enumerate(pool.map(lambda it: read_frames(it.path, 32, 160), items)):
                ea = embedder.embed(fr)
                eb = embedder.embed(np.ascontiguousarray(fr[:, :, ::-1, :]))
                rows32.append(ea)
                rows32_tta.append(0.5 * (ea + eb))
                if k % 60 == 0:
                    print(f"  32fr {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        e32 = np.stack(rows32).astype(np.float32)
        e32_tta = np.stack(rows32_tta).astype(np.float32)
        np.save(e32_path, e32, allow_pickle=False)
        np.save(e32f_path, e32_tta, allow_pickle=False)

    e16 = np.load(ECACHE / "cnn_emb_effb0.npy", allow_pickle=False)
    e_v4 = np.load(ECACHE / "cnn_emb_effb0_2crop224.npy", allow_pickle=False)
    x_v0003 = concat_multiscale(e16, e_v4, l2_norm=True)

    r16, _, _ = _score(pool_embeddings(e16, l2_norm=True), y, src, train, test, folds, "16 frames (160 px)")
    r32, _, _ = _score(pool_embeddings(e32, l2_norm=True), y, src, train, test, folds, "32 frames (160 px)")
    r32t, _, _ = _score(pool_embeddings(e32_tta, l2_norm=True), y, src, train, test, folds, "32 frames + hflip TTA (160 px)")
    rv3, h_v3, o_v3 = _score(x_v0003, y, src, train, test, folds, "v0003 baseline (16fr + 2crop224)")
    r32m, _, _ = _score(
        concat_multiscale(e32_tta, e_v4, l2_norm=True),
        y,
        src,
        train,
        test,
        folds,
        "32fr TTA global + 2-crop 224px",
    )
    t5 = {
        "effb0_16fr": r16,
        "effb0_32fr": r32,
        "effb0_32fr_hflip_tta": r32t,
        "v0003_ref": rv3,
        "multiscale_32fr_tta": r32m,
    }
    p5 = HERE / "reports" / "exp_task5_stability.json"
    p5.write_text(json.dumps(t5, indent=2) + "\n", encoding="utf-8")
    for k, r in t5.items():
        print(f"  {k:24s} | heldAUC={r['heldout_auc']:.3f} heldAcc={r['heldout_acc']:.3f} | rot={r['rotation_mean']:.3f}±{r['rotation_std']:.3f} | brier={r['oof_brier']:.3f}", flush=True)

    # --- Task 6: Face-region check ---
    print("\n=== Task 6: Face-region check (Haar cascade) ===", flush=True)
    if _CASCADE is None:
        print(
            "  SKIPPED: pinned opencv-python-headless build has no cv2.CascadeClassifier; "
            "using upper-centre head/face fallback proxy instead? No — recording honestly as unavailable.",
            flush=True,
        )
        t6_unavail: dict[str, dict[str, object]] = {
            "face_only_haar": {
                "heldout_auc": 0.0,
                "heldout_acc": 0.0,
                "rotation_aucs": [],
                "rotation_mean": 0.0,
                "rotation_std": 0.0,
                "rotation_accs": [],
                "oof_brier": 0.0,
                "verdict": "UNAVAILABLE",
                "notes": "cv2.CascadeClassifier not present in installed opencv-python-headless build",
            }
        }
        (HERE / "reports" / "exp_task6_face_region.json").write_text(
            json.dumps(t6_unavail, indent=2) + "\n", encoding="utf-8"
        )
        return 0
    ef_path = ECACHE / "cnn_emb_effb0_face.npy"
    if ef_path.exists():
        e_face = np.load(ef_path, allow_pickle=False)
        det_rate = float("nan")
    else:
        rows_f: list[NDArray[np.float32]] = []
        rates: list[float] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for k, (crops, rate) in enumerate(pool.map(lambda it: _face_crops_for_video(it.path), items)):
                rows_f.append(embedder.embed(crops))
                rates.append(rate)
                if k % 60 == 0:
                    print(f"  face {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        e_face = np.stack(rows_f).astype(np.float32)
        det_rate = float(np.mean(rates))
        np.save(ef_path, e_face, allow_pickle=False)
        print(f"  mean face-detected frame rate: {det_rate:.1%}", flush=True)

    x_face = pool_embeddings(e_face, l2_norm=True)
    rf, hf, of = _score(x_face, y, src, train, test, folds, f"Haar face crops only (EffNet-B0); mean face frame rate={det_rate:.2f}")
    rc, _, _ = _score(
        np.concatenate([x_v0003, x_face], axis=1),
        y,
        src,
        train,
        test,
        folds,
        "Concatenated v0003 + Haar face embeddings",
    )
    hb = np.clip(sigmoid(0.5 * logit(h_v3) + 0.5 * logit(hf)), CLIP_LO, CLIP_HI)
    ob = np.clip(sigmoid(0.5 * logit(o_v3) + 0.5 * logit(of)), CLIP_LO, CLIP_HI)
    rot_aucs = [safe_auc(y[te], ob[te]) for _, te in folds]
    rot_accs = [float(np.mean((ob[te] >= 0.5) == y[te])) for _, te in folds]
    m_b, s_b = mean_std(rot_aucs)
    om_b, hm_b = compute_metrics(y, ob), compute_metrics(y[test], hb)
    t6 = {
        "face_only_effb0": rf,
        "concat_v0003_face": rc,
        "logit_avg_v0003_face": {
            "heldout_auc": round(hm_b.auc, 4),
            "heldout_acc": round(hm_b.acc, 4),
            "rotation_aucs": [round(a, 4) for a in rot_aucs],
            "rotation_mean": round(m_b, 4),
            "rotation_std": round(s_b, 4),
            "rotation_accs": [round(a, 4) for a in rot_accs],
            "oof_brier": round(om_b.brier, 4),
            "notes": "Equal-weight logit average: v0003 + Haar face-only",
        },
    }
    p6 = HERE / "reports" / "exp_task6_face_region.json"
    p6.write_text(json.dumps(t6, indent=2) + "\n", encoding="utf-8")
    for k, r in t6.items():
        print(f"  {k:24s} | heldAUC={r['heldout_auc']:.3f} heldAcc={r['heldout_acc']:.3f} | rot={r['rotation_mean']:.3f}±{r['rotation_std']:.3f} | brier={r['oof_brier']:.3f}", flush=True)
    print(f"\ncompleted Tasks 5 & 6 in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
