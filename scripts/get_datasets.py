"""Download the datasets the model is trained and tested on, into ../external/.

Usage: python scripts/get_datasets.py          (about 10 GB; safe to run again)
       python scripts/get_datasets.py --more   (14 more GenVideo shards, about 14 GB,
                                               into ../external/more/)

GenBuster-200K-mini and GenBuster-Bench (l8cv, MIT). DeepAction v1 (faridlab; AI clips
CC BY 4.0, real clips under the Pexels licence), one AI clip per action and generator.
Six shards of GenVideo-50k (sshaiton mirror, MIT): ten generators plus real clips.
"""

from __future__ import annotations

import json
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

OUT = Path(__file__).resolve().parents[2] / "external"
DEEPACTION = "faridlab/deepaction_v1"
LABELS = {"real": "real", "fake": "ai"}
GENVIDEO = "sshaiton/GenVideo-50k-shard"
GENVIDEO_SHARDS = (0, 7, 23, 41, 58, 74)  # spread across the 84 shards
MORE_SHARDS = tuple(n for n in range(3, 84, 4) if n not in GENVIDEO_SHARDS)[:14]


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


def genvideo_target(name: str, meta: dict[str, object]) -> Path | None:
    """Where one GenVideo clip belongs, from the label stored beside it."""
    label = LABELS.get(str(meta.get("label")))
    source = "".join(c for c in str(meta.get("generator", "")).lower() if c.isalnum())
    if label is None or not source or not name.lower().endswith(".mp4"):
        return None
    if label == "real":
        source = "genvideo"
    return Path("genvideo", label, source, Path(name).name)


def genvideo(shards: tuple[int, ...] = GENVIDEO_SHARDS) -> None:
    for n in shards:
        done = OUT / f".genvideo{n}.done"
        if done.exists():
            continue
        path = Path(
            hf_hub_download(
                GENVIDEO,
                f"dataset_shard_{n:06d}.tar",
                repo_type="dataset",
                local_dir=OUT / "downloads" / "GenVideo-50k-shard",
            )
        )
        with tarfile.open(path) as t:
            members = {m.name: m for m in t.getmembers() if m.isfile()}
            for name, member in members.items():
                side = members.get(name.rsplit(".", 1)[0] + ".json")
                if not name.endswith(".mp4") or side is None:
                    continue
                meta = json.load(t.extractfile(side))  # type: ignore[arg-type]
                target = genvideo_target(name, meta)
                src = t.extractfile(member)
                if target is None or src is None:
                    continue
                dst = OUT / target  # built from a cleaned source and a bare file name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open("wb") as out:
                    shutil.copyfileobj(src, out)
        path.unlink()
        done.touch()


def main() -> int:
    global OUT
    if sys.argv[1:] == ["--more"]:
        OUT = OUT / "more"
        OUT.mkdir(parents=True, exist_ok=True)
        genvideo(MORE_SHARDS)
        print("more", sum(1 for _ in OUT.rglob("*.mp4")), "videos")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    genbuster("l8cv/GenBuster-200K-mini", "GenBuster-200K-mini.zip")
    genbuster("l8cv/GenBuster-Bench", "GenBuster-Bench.zip")
    deepaction()
    genvideo()
    for root in ("genbuster-train", "genvideo", "genbuster-bench", "deepaction"):
        print(root, sum(1 for _ in (OUT / root).rglob("*.mp4")), "videos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
