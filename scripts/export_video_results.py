"""Developer tool: write the per-video label/score table the "Video results" page reads.

Scores are out-of-fold (leave-one-real-source-out): each video is scored by a model
that never saw its source, so the table is an honest view, not a memorised one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import labels_of, rotation_folds, sources_of
from truthlens.modeling.store import ModelRegistry

HERE = Path(__file__).resolve().parents[1]
SCORES = "cnn_v6_effnet_vit.npz"  # out-of-fold scores of the current model (v0004)


def main() -> int:
    cfg = load_config()
    items = load_items(HERE.parent / "data", cfg)
    y, src = labels_of(items), sources_of(items)
    reg = ModelRegistry(HERE / "models")
    manifest = reg.current_manifest()
    p = np.load(HERE / "work" / "scores" / SCORES)["oof"]
    folds = rotation_folds(items)
    auc = float(np.mean([roc_auc_score(y[te], p[te]) for _, te in folds]))
    want = float(manifest["metrics"]["rotation_auc_mean"])
    if abs(auc - want) > 1e-6:  # the table must describe the model that is live
        raise SystemExit(
            f"{SCORES} does not match the current model ({auc:.4f} vs {want:.4f})"
        )
    low, high = (float(manifest["thresholds"][k]) for k in ("low", "high"))
    verdict = np.where(
        p < low, "likely real", np.where(p > high, "likely AI", "uncertain")
    )
    truth = np.where(y == 1, "likely AI", "likely real")
    outcome = np.where(
        verdict == truth,
        "correct",
        np.where(verdict == "uncertain", "uncertain", "wrong"),
    )
    out = pd.DataFrame(
        {
            "filename": [i.name for i in items],
            "label": np.where(y == 1, "AI", "Real"),
            "source": [s.split(":", 1)[1] for s in src],
            "p_fake": np.round(p, 4),
            "verdict": verdict,
            "outcome": outcome,
        }
    )
    dest = HERE / "work" / "results" / "videos_oof.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    (dest.parent / "videos_oof.meta.json").write_text(
        json.dumps({"model_version": manifest["version"], "thresholds": [low, high]})
    )
    print(manifest["version"], len(out), out["outcome"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
