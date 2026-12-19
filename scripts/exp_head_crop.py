"""Experiment: score the head-and-shoulders region, so props and captions matter less.

The Grad-CAM of the shipped model puts heat on laptops, microphones and captions. This
crops the upper-centre of each cached 160 px frame (no face detector needed), embeds it with
the same frozen EfficientNet-B0 and evaluates it with the same recipe, held-out 80 plus the
4-fold source rotation. Training videos only; never testdata/. Aggregates only.

Resumable: python scripts/exp_head_crop.py [seconds_budget]
Set TL_PATH_FROM / TL_PATH_TO when the frame cache was built under a different folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from bench_backbones import CLIP_HI, CLIP_LO, ECACHE, FCACHE, HERE, _score
from numpy.typing import NDArray

from truthlens.cnn.detector import concat_multiscale
from truthlens.cnn.pretrained import FrameEmbedder
from truthlens.cnn.training import device
from truthlens.cnn.v3 import compute_metrics, logit, pool_embeddings, sigmoid
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    sources_of,
    summarize,
)

REGIONS = {  # (x0, x1, y0, y1) as fractions of the frame
    "head": (0.25, 0.75, 0.0, 0.5),
    "upper": (0.15, 0.85, 0.0, 0.65),
}
OUT = HERE / "reports" / "exp_task7_head_crop.json"
SCRATCH = Path(os.environ.get("TL_HEAD_CACHE", HERE / "features_cache" / "head_crop"))


def _cache_file(video: Path, n: int = 16, size: int = 160) -> Path:
    st = video.stat()
    real = str(video.resolve())
    a, b = os.environ.get("TL_PATH_FROM"), os.environ.get("TL_PATH_TO")
    if a and b:
        real = real.replace(a, b)
    tag = f"{real}|{st.st_size}|{st.st_mtime_ns}|{n}|{size}"
    return FCACHE / (hashlib.sha256(tag.encode()).hexdigest()[:24] + ".npy")


def _crops(frames: NDArray[np.uint8], box: tuple[float, float, float, float]) -> NDArray[np.uint8]:
    h, w = frames.shape[1], frames.shape[2]
    x0, x1, y0, y1 = box
    sub = frames[:, int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)]
    return np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_CUBIC) for f in sub])


def _evaluate(label: str, x, y, src, train, test, folds, ref):  # type: ignore[no-untyped-def]
    oof, held = _score(label, x, y, src, train, test, folds)
    return _row(label, oof, held, y, train, test, folds, ref)


def _row(label, oof, held, y, train, test, folds, ref):  # type: ignore[no-untyped-def]
    rep = summarize(y, held, test, oof, folds)
    accs = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    row = {
        "heldout_auc": round(rep.heldout_auc, 4),
        "heldout_acc": round(rep.heldout_acc, 4),
        "rotation_aucs": [round(a, 4) for a in rep.fold_aucs],
        "rotation_mean": round(rep.rotation_mean, 4),
        "rotation_std": round(rep.rotation_std, 4),
        "rotation_accs": [round(a, 4) for a in accs],
        "oof_brier": round(compute_metrics(y, oof).brier, 4),
        "notes": label,
    }
    if ref is not None:
        ok = (
            row["rotation_mean"] > ref["rotation_mean"]
            and row["heldout_acc"] >= ref["heldout_acc"]
            and min(row["rotation_aucs"]) >= min(ref["rotation_aucs"]) - 0.002
        )
        row["verdict"] = "PASS (rule 6)" if ok else "REJECT (rule 6)"
    else:
        row["verdict"] = "BASELINE"
    return row


def main() -> int:
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
    t0 = time.time()
    items = load_items(HERE.parent / "data", load_config())
    SCRATCH.mkdir(parents=True, exist_ok=True)
    emb = FrameEmbedder(HERE / "models" / "pretrained", device())
    done = 0
    for k, it in enumerate(items):
        todo = [r for r in REGIONS if not (SCRATCH / f"{k:03d}_{r}.npy").exists()]
        if todo and time.time() - t0 < budget:
            frames = np.load(_cache_file(it.path), allow_pickle=False)
            for r in todo:
                e = emb.embed(_crops(frames, REGIONS[r]))
                np.save(SCRATCH / f"{k:03d}_{r}.npy", e)
        done += all((SCRATCH / f"{k:03d}_{r}.npy").exists() for r in REGIONS)
    print(f"embedded {done}/{len(items)} videos in {time.time() - t0:.0f}s", flush=True)
    if done < len(items):
        return 3

    y, src = labels_of(items), sources_of(items)
    train, test = heldout_split(items)
    folds = rotation_folds(items)
    e3 = np.load(ECACHE / "cnn_emb_effb0.npy", allow_pickle=False)
    e4 = np.load(ECACHE / "cnn_emb_effb0_2crop224.npy", allow_pickle=False)
    vit = np.load(ECACHE / "cnn_emb_vit_b_16_224.npy", allow_pickle=False)
    x_v4 = np.concatenate(
        [concat_multiscale(e3, e4, l2_norm=True), pool_embeddings(vit, l2_norm=True)], axis=1
    )
    results: dict[str, dict] = {}
    ref_oof, ref_held = _score("v0004 reference", x_v4, y, src, train, test, folds)
    results["v0004_ref"] = _row("v0004 shipped", ref_oof, ref_held, y, train, test, folds, None)
    ref = results["v0004_ref"]
    for r in REGIONS:
        e = np.stack([np.load(SCRATCH / f"{k:03d}_{r}.npy") for k in range(len(items))])
        xc = pool_embeddings(e, l2_norm=True)
        oof_c, held_c = _score(f"{r} crop alone", xc, y, src, train, test, folds)
        results[f"{r}_crop_alone"] = _row(f"{r} crop alone", oof_c, held_c, y, train, test, folds, ref)
        results[f"v0004_plus_{r}_concat"] = _evaluate(
            f"v0004 + {r} crop (concat)", np.concatenate([x_v4, xc], axis=1),
            y, src, train, test, folds, ref,
        )
        ob = np.clip(sigmoid((logit(ref_oof) + logit(oof_c)) / 2), CLIP_LO, CLIP_HI)
        hb = np.clip(sigmoid((logit(ref_held) + logit(held_c)) / 2), CLIP_LO, CLIP_HI)
        results[f"v0004_plus_{r}_logit_avg"] = _row(
            f"v0004 + {r} crop (logit average)", ob, hb, y, train, test, folds, ref
        )
    OUT.write_text(json.dumps(results, indent=1))
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
