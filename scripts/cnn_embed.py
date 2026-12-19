"""Developer tool: cache frozen EfficientNet-B0 embeddings for the 312 videos."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from truthlens.cnn.frames import load_or_extract
from truthlens.cnn.pretrained import FrameEmbedder
from truthlens.cnn.training import device

HERE = Path(__file__).resolve().parents[1]
N, SIZE = 16, 160


def main() -> int:
    data = HERE.parent / "data"
    vids = sorted((data / "original_videos").glob("*.mp4")) + sorted(
        (data / "fake_reels").glob("*.mp4")
    )
    emb = FrameEmbedder(HERE / "models" / "pretrained", device())
    out = np.stack(
        [
            emb.embed(
                load_or_extract(HERE / "features_cache" / "cnn_frames", v, N, SIZE)
            )
            for v in vids
        ]
    )
    dest = HERE / "features_cache" / "cnn_emb_effb0.npy"
    np.save(dest, out, allow_pickle=False)
    print("saved", out.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
