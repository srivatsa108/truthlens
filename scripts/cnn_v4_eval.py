"""Developer tool: does the aspect-preserving 2-crop 224 px embedding beat v3's?

Same procedure for both embeddings: pick the variant on training-side rotation only,
then score once on the fixed held-out 80 and on the 4-fold rotation.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "v3eval", HERE / "scripts" / "cnn_v3_eval.py"
)
assert _spec and _spec.loader
v3 = importlib.util.module_from_spec(_spec)
sys.modules["v3eval"] = v3
_spec.loader.exec_module(v3)

from truthlens.cnn.v3 import fit_linear_branch  # noqa: E402
from truthlens.config import load_config  # noqa: E402
from truthlens.evaluation.data import load_items  # noqa: E402
from truthlens.evaluation.splits import (  # noqa: E402
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    sources_of,
    summarize,
)
from truthlens.modeling.dataset import item_key  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run(tag: str, emb: np.ndarray, items, y, src, save: str | None) -> dict[str, float]:
    train, test = heldout_split(items)
    tr_folds, folds = rotation_folds(items, subset=train), rotation_folds(items)
    foren = np.zeros((len(items), 1), dtype=np.float32)
    best, best_auc = None, -1.0
    for spec in (s for s in v3.VARIANTS if s.kind == "emb"):
        x = v3._features_for(spec, emb, foren)
        _, m, _, _ = v3._eval_on_folds(x, y, src, tr_folds, spec)
        if m > best_auc:
            best, best_auc = spec, m
    x = v3._features_for(best, emb, foren)
    oof, _, _, _ = v3._eval_on_folds(x, y, src, folds, best)
    br = fit_linear_branch(
        x[train],
        y[train],
        [src[int(i)] for i in train],
        scaler_kind=best.scaler_kind,
        source_balanced=best.source_balanced,
        calibrate=best.calibrate,
        seed=0,
    )
    held = np.clip(br.predict(x[test], calibrate=best.calibrate), 0.02, 0.98)
    rep = summarize(y, held, test, oof, folds)
    k = int(np.sum((held >= 0.5) == y[test]))
    lo, hi = wilson(k, len(test))
    rot_acc = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    print(
        f"[{tag}] variant={best.name} train-side rot AUC={best_auc:.3f}\n"
        f"   held-out AUC={rep.heldout_auc:.3f} acc@0.5={k / len(test):.3f} "
        f"(95% Wilson {lo:.2f}-{hi:.2f}, video-level)\n"
        f"   rotation AUC={rep.rotation_mean:.3f}±{rep.rotation_std:.3f} "
        f"acc@0.5={np.mean(rot_acc):.3f} per-fold={[round(a, 2) for a in rot_acc]}",
        flush=True,
    )
    if save:
        save_scores(
            HERE / "work" / "scores" / save, [item_key(i) for i in items], held, oof
        )
    return {
        "auc": rep.heldout_auc,
        "acc": k / len(test),
        "rot": rep.rotation_mean,
        "racc": float(np.mean(rot_acc)),
    }


def main() -> int:
    items = load_items(HERE.parent / "data", load_config())
    y, src = labels_of(items), sources_of(items)
    cache = HERE / "features_cache"
    a = run(
        "v3 emb (160 px squashed)",
        np.load(cache / "cnn_emb_effb0.npy"),
        items,
        y,
        src,
        None,
    )
    b = run(
        "v4 emb (2-crop 224 px)",
        np.load(cache / "cnn_emb_effb0_2crop224.npy"),
        items,
        y,
        src,
        "cnn_v4.npz",
    )
    wins = b["auc"] >= a["auc"] and b["rot"] >= a["rot"] and b["acc"] >= a["acc"]
    print(
        "VERDICT: keep v4"
        if wins
        else "VERDICT: keep v3 (v4 does not beat it on every measure)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
