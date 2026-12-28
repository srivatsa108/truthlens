"""Download the datasets the model is trained and tested on, into ../external/.

Usage: python scripts/get_datasets.py   (about 10 GB; safe to run again)

GenBuster-200K-mini and GenBuster-Bench (l8cv, MIT). DeepAction v1 (faridlab; AI clips
CC BY 4.0, real clips under the Pexels licence), one AI clip per action and generator.
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

OUT = Path(__file__).resolve().parents[2] / "external"
DEEPACTION = "faridlab/deepaction_v1"
LABELS = {"real": "real", "fake": "ai"}


def target_for(member: str) -> Path | None:
    """Where one archive member belongs, or None if it is not a video we use."""
    parts = Path(member).parts
    if not member.lower().endswith(".mp4") or ".." in parts:
        return None
    if parts[0] == "train" and len(parts) > 2 and parts[1] in LABELS:
        source = parts[2] if len(parts) > 3 else parts[1]
        return Path("genbuster-train", LABELS[parts[1]], source, parts[-1])
    if parts[0] == "GenBuster-Bench" and len(parts) > 3 and parts[2] in LABELS:
        source = parts[3] if len(parts) > 4 else parts[2]
        return Path("genbuster-bench", parts[1], LABELS[parts[2]], source, parts[-1])
    return None


def genbuster(repo: str, archive: str) -> None:
    done = OUT / f".{archive}.done"
    if done.exists():
        return
    path = Path(
        hf_hub_download(repo, archive, repo_type="dataset", local_dir=OUT / "downloads")
    )
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            target = target_for(info.filename)
            if target is None:
                continue
            dst = OUT / target
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, dst.open("wb") as out:
                shutil.copyfileobj(src, out)
    path.unlink()  # the videos are extracted; keep the disk free
    done.touch()


def deepaction() -> None:
    for name in HfApi().list_repo_files(DEEPACTION, repo_type="dataset"):
        parts = Path(name).parts
        if len(parts) != 3 or not name.endswith(".mp4"):
            continue
        folder, action, clip = parts
        if folder != "Pexels" and clip != "a.mp4":
            continue
        label = "real" if folder == "Pexels" else "ai"
        dst = OUT / "deepaction" / label / folder.lower() / f"{action}_{clip}"
        if dst.exists():
            continue
        got = hf_hub_download(
            DEEPACTION, name, repo_type="dataset", local_dir=OUT / "downloads" / "da"
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(got, dst)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    genbuster("l8cv/GenBuster-200K-mini", "GenBuster-200K-mini.zip")
    genbuster("l8cv/GenBuster-Bench", "GenBuster-Bench.zip")
    deepaction()
    for root in ("genbuster-train", "genbuster-bench", "deepaction"):
        print(root, sum(1 for _ in (OUT / root).rglob("*.mp4")), "videos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
