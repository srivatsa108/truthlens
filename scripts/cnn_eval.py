"""Developer tool: score CNN v1 on the held-out 80 and on the 4-fold rotation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from truthlens.cnn.frames import source_group
from truthlens.cnn.training import load_stacks, predict, train_model
from truthlens.domain.interfaces import LabeledVideo
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    summarize,
)
from truthlens.modeling.dataset import item_key

HERE = Path(__file__).resolve().parents[1]
DATA = HERE.parent / "data"
N, SIZE, EPOCHS = 16, 160, 12


def main() -> int:
    items = [
        LabeledVideo(p, p.name, 0)
        for p in sorted((DATA / "original_videos").glob("*.mp4"))
    ]
    items += [
        LabeledVideo(p, p.name, 1) for p in sorted((DATA / "fake_reels").glob("*.mp4"))
    ]
    y = labels_of(items)
    x = load_stacks(items, HERE / "features_cache" / "cnn_frames", N, SIZE)
    train, test = heldout_split(items)
    print(f"train={len(train)} test={len(test)} total={len(items)}", flush=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    t0 = time.time()
    model = train_model(x[train], y[train], EPOCHS, log=log)
    held = np.clip(predict(model, x[test]), 0.02, 0.98)
    print(f"held-out fit+pred done in {time.time() - t0:.1f}s", flush=True)
    folds = rotation_folds(items)
    oof = np.full(len(items), np.nan)
    for k, (tr, te) in enumerate(folds):
        tk = time.time()
        print(f"fold {k + 1}/{len(folds)} (tr={len(tr)}, te={len(te)})", flush=True)
        m = train_model(x[tr], y[tr], EPOCHS, seed=k)
        oof[te] = np.clip(predict(m, x[te]), 0.02, 0.98)
        print(f"  fold {k + 1} done in {time.time() - tk:.1f}s", flush=True)
    rep = summarize(y, held, test, oof, folds)
    save_scores(
        HERE / "work" / "scores" / "cnn_v1.npz", [item_key(i) for i in items], held, oof
    )
    print("Per-source held-out mean p_fake:")
    test_items = [items[i] for i in test]
    for src in sorted({source_group(i.name, i.label) for i in test_items}):
        mask = np.array([source_group(i.name, i.label) == src for i in test_items])
        print(f"  {src}: mean p_fake={held[mask].mean():.3f} n={mask.sum()}")
    print("RESULT cnn_v1", rep)
    print("ROW cnn_v1 |", rep.row())
    return 0


if __name__ == "__main__":
    sys.exit(main())
