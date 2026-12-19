"""Developer tool: extract the hand-crafted features for all labelled videos."""

from __future__ import annotations

import sys
from pathlib import Path

from truthlens.config import load_config
from truthlens.ingest.backend import SubprocessBackend
from truthlens.modeling.dataset import extract_table
from truthlens.modeling.labels import FolderLabelSource

HERE = Path(__file__).resolve().parents[1]


def main() -> int:
    cfg = load_config()
    data = HERE.parent / "data"
    items = FolderLabelSource(
        data / "original_videos", data / "fake_reels", cfg.ingest.extensions
    ).labeled()
    backend = SubprocessBackend(cfg.limits.decode_timeout_s)
    work = HERE / "work"
    df, bad = extract_table(
        items,
        backend,
        work,
        progress=lambda f, m: print(m, flush=True) if int(f * 312) % 20 == 0 else None,
    )
    from collections import Counter

    print(f"rows={len(df)} failed={len(bad)}", dict(Counter(b["reason"] for b in bad)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
