"""Store "was this right?" answers, and the video only if its owner agreed."""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from pathlib import Path

MAX_KEPT_BYTES = 2 * 1024**3
MAX_ANSWERS_BYTES = 20 * 1024**2
_LOCK = threading.Lock()


def record(
    work_dir: Path,
    answer: str,
    verdict: str,
    p_fake: float,
    model: str,
    video: Path | None,
) -> bool:
    """Append one answer. Returns whether the video was kept."""
    folder = work_dir / "feedback"
    with _LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "answers.jsonl"
        if log.exists() and log.stat().st_size > MAX_ANSWERS_BYTES:
            return False
        kept = None
        used = sum(p.stat().st_size for p in folder.iterdir())
        if video is not None and used + video.stat().st_size <= MAX_KEPT_BYTES:
            kept = f"{uuid.uuid4().hex}{video.suffix}"
            shutil.copyfile(video, folder / kept)
        row = {
            "at": int(time.time()), "answer": answer, "verdict": verdict,
            "p_fake": p_fake, "model": model, "video": kept,
        }  # fmt: skip
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    return kept is not None
