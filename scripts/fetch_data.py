"""Download a Hugging Face or Kaggle dataset into ../external/<real|ai>/<name>/.

Usage:
  python scripts/fetch_data.py hf OWNER/NAME --label ai --licence "CC BY-NC 4.0" --include "*.zip"
  python scripts/fetch_data.py kaggle OWNER/NAME --label real --licence "CC0"
Read the dataset page first and pass its licence. Kaggle needs your own API token.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from truthlens.cnnrnn.data import EXTENSIONS

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz")


def download(
    provider: str, dataset: str, include: list[str] | None, into: Path
) -> Path:
    if provider == "hf":
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                dataset, repo_type="dataset", allow_patterns=include, local_dir=into
            )
        )
    import kagglehub

    return Path(kagglehub.dataset_download(dataset))


def _copy_videos(source: Path, dest: Path, limit: int) -> int:
    """Copy video files only, under fresh numbered names."""
    have = len(list(dest.iterdir()))
    for p in sorted(source.rglob("*")):
        if have >= limit:
            break
        if p.suffix.lower() in EXTENSIONS and p.is_file() and not p.is_symlink():
            shutil.copyfile(p, dest / f"{have:06d}{p.suffix.lower()}")
            have += 1
    return have


def gather(downloaded: Path, dest: Path, limit: int) -> int:
    """Videos found directly, then inside archives. Archive paths cannot escape."""
    dest.mkdir(parents=True, exist_ok=True)
    count = _copy_videos(downloaded, dest, limit)
    for p in sorted(downloaded.rglob("*")):
        if count >= limit or not p.name.lower().endswith(ARCHIVES):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            if p.suffix.lower() == ".zip":
                with zipfile.ZipFile(p) as z:
                    z.extractall(tmp)  # noqa: S202 - zipfile drops absolute and ".." parts
            else:
                with tarfile.open(p) as t:
                    t.extractall(tmp, filter="data")
            count = _copy_videos(Path(tmp), dest, limit)
    return count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("provider", choices=["hf", "kaggle"])
    ap.add_argument("dataset", help="OWNER/NAME")
    ap.add_argument("--label", choices=["real", "ai"], required=True)
    ap.add_argument("--licence", required=True)
    ap.add_argument("--include", nargs="*", help="Hugging Face file patterns")
    ap.add_argument("--limit", type=int, default=2000, help="most videos to keep")
    ap.add_argument("--out", type=Path, default=ROOT.parent / "external")
    args = ap.parse_args(argv)
    if not args.licence.strip():
        ap.error("--licence must name the dataset's licence")

    name = args.dataset.replace("/", "__")
    dest = args.out / args.label / name
    got = download(
        args.provider, args.dataset, args.include, args.out / "downloads" / name
    )
    count = gather(got, dest, args.limit)

    manifest = args.out / "manifest.json"
    rows = json.loads(manifest.read_text()) if manifest.exists() else []
    rows = [r for r in rows if (r["dataset"], r["label"]) != (args.dataset, args.label)]
    rows.append({"provider": args.provider, "dataset": args.dataset, "label": args.label,
                 "licence": args.licence, "videos": count})  # fmt: skip
    manifest.write_text(json.dumps(rows, indent=2))
    print(f"{count} videos in {dest}")
    return 0 if count else 1


if __name__ == "__main__":
    sys.exit(main())
