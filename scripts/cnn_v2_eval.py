"""Developer tool: score CNN v2a (mean-pool + logistic) and v2b (GRU)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from truthlens.cnn.heads import GruHead, MeanPoolLogistic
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
HEADS: dict[str, Callable[[int], Any]] = {
    "cnn_v2a": lambda seed: MeanPoolLogistic(seed=seed),
    "cnn_v2b": lambda seed: GruHead(seed=seed),
}


def main() -> int:
    items = [
        LabeledVideo(p, p.name, 0)
        for p in sorted((DATA / "original_videos").glob("*.mp4"))
    ]
    items += [
        LabeledVideo(p, p.name, 1) for p in sorted((DATA / "fake_reels").glob("*.mp4"))
    ]
    y = labels_of(items)
    x = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    train, test = heldout_split(items)
    folds = rotation_folds(items)
    for name, make in HEADS.items():
        held = np.clip(make(0).fit(x[train], y[train]).predict(x[test]), 0.02, 0.98)
        oof = np.full(len(items), np.nan)
        for k, (tr, te) in enumerate(folds):
            oof[te] = np.clip(make(k).fit(x[tr], y[tr]).predict(x[te]), 0.02, 0.98)
        rep = summarize(y, held, test, oof, folds)
        save_scores(
            HERE / "work" / "scores" / f"{name}.npz",
            [item_key(i) for i in items],
            held,
            oof,
        )
        print(f"RESULT {name}", rep, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
