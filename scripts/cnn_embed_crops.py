"""Developer tool: EfficientNet-B0 embeddings of two square crops per frame (224 px).

Per frame the two crop embeddings are averaged, so downstream heads are unchanged.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from truthlens.cnn.crops import read_square_crops
from truthlens.cnn.pretrained import FrameEmbedder
from truthlens.cnn.training import device
from truthlens.config import load_config
from truthlens.evaluation.data import load_items

HERE = Path(__file__).resolve().parents[1]
N, SIZE = 16, 224


def main() -> int:
    items = load_items(HERE.parent / "data", load_config())
    emb = FrameEmbedder(HERE / "models" / "pretrained", device())
    out = np.zeros((len(items), N, 1280), dtype=np.float32)
    with ThreadPoolExecutor(4) as pool:
        for k, crops in enumerate(
            pool.map(lambda i: read_square_crops(i.path, N, SIZE), items)
        ):
            e = emb.embed(crops.reshape(-1, SIZE, SIZE, 3)).reshape(N, 2, -1)
            out[k] = e.mean(axis=1)
            if k % 40 == 0:
                print(f"{k}/{len(items)}", flush=True)
    np.save(
        HERE / "features_cache" / "cnn_emb_effb0_2crop224.npy", out, allow_pickle=False
    )
    print("saved", out.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
