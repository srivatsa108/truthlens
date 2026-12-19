"""Load the labelled videos and the cached per-video representations, in one order."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from truthlens.config import AppConfig
from truthlens.domain.interfaces import LabeledVideo
from truthlens.modeling.dataset import family_of, feature_columns, item_key
from truthlens.modeling.labels import FolderLabelSource


def load_items(data_dir: Path, cfg: AppConfig) -> list[LabeledVideo]:
    """Real first, then AI, each sorted by name: the order every cache uses."""
    return list(
        FolderLabelSource(
            data_dir / "original_videos", data_dir / "fake_reels", cfg.ingest.extensions
        ).labeled()
    )


def feature_matrix(
    items: list[LabeledVideo], features_csv: Path, cfg: AppConfig
) -> NDArray[np.float64]:
    """Hand-crafted content features (no metadata), missing values -> column median."""
    df = pd.read_csv(features_csv).set_index("key").loc[[item_key(i) for i in items]]
    cols = [
        c
        for c in feature_columns(df.reset_index(), False)
        if family_of(c) in cfg.features.enabled
    ]
    x = df[cols].to_numpy(dtype=float)
    x = np.where(np.isfinite(x), x, np.nan)
    return np.where(np.isnan(x), np.nanmedian(x, axis=0), x)


def embeddings(path: Path) -> NDArray[np.float32]:
    out: NDArray[np.float32] = np.load(path, allow_pickle=False)
    return out
