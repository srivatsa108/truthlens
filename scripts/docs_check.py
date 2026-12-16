"""Docs gate: generated sections exist, and no placeholder text is left behind."""

from __future__ import annotations

import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
REQUIRED = {
    "EVALUATION.md": ["audit", "eda", "model", "rigor", "faithfulness"],
    "MODEL_SELECTION.md": ["result"],
    "FEATURE_HYPOTHESES.md": ["evidence", "ablation"],
    "MODEL_CARD.md": ["card"],
    "FAILURE_GALLERY.md": ["gallery"],
}
PLACEHOLDER = re.compile(r"\[\[[^\]]+\]\]|TODO|Not generated yet|Not trained yet")


def main() -> int:
    errors: list[str] = []
    for name, tags in REQUIRED.items():
        path = DOCS / name
        if not path.exists():
            errors.append(f"{name}: missing (run the matching job on the real data)")
            continue
        text = path.read_text()
        for tag in tags:
            if f"<!-- BEGIN:{tag} -->" not in text:
                errors.append(f"{name}: section '{tag}' has not been generated")
    for path in sorted(DOCS.glob("*.md")):
        if path.name == "TEACHBACK.md":
            continue
        for n, line in enumerate(path.read_text().splitlines(), start=1):
            if PLACEHOLDER.search(line):
                errors.append(f"{path.name}:{n}: placeholder left: {line.strip()[:70]}")
    if errors:
        print("docs-check FAILED:\n  " + "\n  ".join(errors))
        return 1
    print("docs-check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
