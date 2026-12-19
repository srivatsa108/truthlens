"""Developer tool: train the CNN on the source-based train split, score the test split."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from truthlens.cnn.frames import source_group
from truthlens.cnn.training import (
    load_stacks,
    predict,
    train_model,
)
from truthlens.domain.interfaces import LabeledVideo
from truthlens.evaluation.splits import heldout_split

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
    train_idx, test_idx = heldout_split(items)
    sp_train = [items[i] for i in train_idx]
    sp_test = [items[i] for i in test_idx]
    print(f"train={len(sp_train)} test={len(sp_test)}", flush=True)
    cache = HERE / "features_cache" / "cnn_frames"
    xtr = load_stacks(sp_train, cache, N, SIZE)
    ytr = np.array([i.label for i in sp_train])
    xte = load_stacks(sp_test, cache, N, SIZE)
    yte = np.array([i.label for i in sp_test])
    t = time.time()
    model = train_model(xtr, ytr, EPOCHS, log=lambda m: print(m, flush=True))
    p = np.clip(predict(model, xte), 0.02, 0.98)
    print(f"trained in {time.time() - t:.0f}s")
    print(
        f"TEST AUC={roc_auc_score(yte, p):.3f} acc={accuracy_score(yte, p >= 0.5):.3f}"
    )
    for src in sorted({source_group(i.name, i.label) for i in sp_test}):
        m = np.array([source_group(i.name, i.label) == src for i in sp_test])
        print(f"  {src}: mean p_fake={p[m].mean():.3f} n={m.sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
