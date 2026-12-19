"""Find why one clip fails in the app. Usage: python scripts/diagnose_clip.py <video.mp4>

Runs the same steps as the Detect page (frame extraction, scoring, report) one at a time
and prints the first error with its traceback. Prints no video content.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from truthlens.bootstrap import build_deps


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    deps = build_deps(autostart=False)
    svc = deps.service()
    print("service:", type(svc).__name__, "model:", getattr(svc, "version", "?"))
    steps = []
    if hasattr(svc, "_multiscale"):
        steps.append(("extract frames", lambda: svc._multiscale(path)))  # noqa: SLF001
    steps.append(("full analysis", lambda: svc.analyze(path)))  # type: ignore[attr-defined]
    for name, fn in steps:
        try:
            fn()
            print(f"OK   {name}")
        except Exception:  # noqa: BLE001 - this tool exists to show the error
            print(f"FAIL {name}")
            traceback.print_exc()
            return 1
    print("All steps passed: the error is in the API or UI layer, not the model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
