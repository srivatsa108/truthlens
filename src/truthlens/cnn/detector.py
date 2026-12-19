"""Video -> p_fake with the saved CNN-embedding model. Offline; no network."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from truthlens.cnn.artifact import LoadedBranch, load_branch
from truthlens.cnn.frames import read_frames
from truthlens.cnn.pretrained import FrameEmbedder
from truthlens.cnn.training import device
from truthlens.cnn.v3 import pool_embeddings
from truthlens.domain.models import Verdict


class CnnDetector:
    def __init__(
        self, model_root: Path, weights_dir: Path, version: str | None = None
    ) -> None:
        self._loaded: LoadedBranch = load_branch(model_root, version)
        m = self._loaded.manifest
        self._n, self._size = int(m["frames"]), int(m["frame_size"])
        self._recipe = m["recipe"]
        self._clip = (float(m["clip"][0]), float(m["clip"][1]))
        self._embedder = FrameEmbedder(weights_dir, device())

    @property
    def version(self) -> str:
        return self._loaded.version

    @property
    def manifest(self) -> dict[str, object]:
        return self._loaded.manifest

    @property
    def thresholds(self) -> tuple[float, float]:
        t = self._loaded.manifest["thresholds"]
        return float(t["low"]), float(t["high"])

    def p_fake(self, video: Path) -> float:
        frames = read_frames(video, self._n, self._size)
        emb = self._embedder.embed(frames)[None]  # (1, n, 1280)
        x = pool_embeddings(
            emb,
            l2_norm=self._recipe["l2_norm"],
            include_temporal=self._recipe["include_temporal"],
        )
        p = float(self._loaded.branch.predict(x, calibrate=True)[0])
        return float(np.clip(p, *self._clip))

    def verdict(self, p: float) -> Verdict:
        low, high = self.thresholds
        return (
            Verdict.LIKELY_REAL
            if p < low
            else Verdict.LIKELY_AI
            if p > high
            else Verdict.UNCERTAIN
        )
