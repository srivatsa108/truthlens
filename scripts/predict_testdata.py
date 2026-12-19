"""Score the unlabelled test clips ONCE with the current model and write predictions.csv.

Usage: python scripts/predict_testdata.py <testdata_dir> <output_csv> [seconds_budget]

Resumable: each clip's score is stored in a small JSON next to the output as soon as it is
computed, so a rerun never scores a clip twice. predictions.csv is written only when every
clip has a score. Header: filename,p_fake. Writes no video content.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from truthlens.bootstrap import build_deps


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
    clips = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".webm"}
    )
    store = out.with_suffix(".scores.json")
    scores: dict[str, float] = json.loads(store.read_text()) if store.exists() else {}
    svc = build_deps(autostart=False).service()
    print("model:", getattr(svc, "version", "?"), "| clips:", len(clips), flush=True)
    t0 = time.time()
    for c in clips:
        if c.name in scores:
            continue
        if time.time() - t0 > budget:
            break
        scores[c.name] = float(svc.score_video(c))  # type: ignore[attr-defined]
        store.write_text(json.dumps(scores, indent=1))
        print(f"  {len(scores)}/{len(clips)} {c.name}", flush=True)
    if len(scores) < len(clips):
        print(f"{len(scores)}/{len(clips)} scored; run again to continue.")
        return 3
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "p_fake"])
        for c in clips:
            w.writerow([c.name, f"{scores[c.name]:.6f}"])
    print("wrote", out, len(clips), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
