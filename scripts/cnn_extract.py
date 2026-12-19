"""Developer tool: build the CNN frame cache for the labelled videos (parallel)."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from truthlens.cnn.frames import load_or_extract
from truthlens.errors import TruthLensError

ROOT = Path(__file__).resolve().parents[2]
N, SIZE = 16, 160


def main() -> int:
    cache = Path(__file__).resolve().parents[1] / "features_cache" / "cnn_frames"
    vids = sorted((ROOT / "data").glob("*/*.mp4"))

    def one(p: Path) -> str | None:
        try:
            load_or_extract(cache, p, N, SIZE)
            return None
        except TruthLensError as exc:
            return f"{p.parent.name}: {exc.message}"

    with ThreadPoolExecutor(6) as pool:
        bad = [r for r in pool.map(one, vids) if r]
    print(f"videos={len(vids)} failed={len(bad)}")
    for b in bad:
        print(b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
