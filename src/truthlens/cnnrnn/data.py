"""Collect videos, normalise their format, cache frames, hold some out."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from truthlens.cnn.frames import FrameStack, cache_path, read_frames, source_group
from truthlens.errors import DecodeError

# 8 frames over the first 2 s: short generated clips and long real ones look alike.
FRAMES, SIZE, SECONDS = 8, 160, 2
EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
SUPPLIED = (("original_videos", 0), ("fake_reels", 1))
LABELS = (("real", 0), ("ai", 1))


@dataclass(frozen=True)
class Item:
    path: Path
    label: int  # 0 real, 1 AI
    source: str  # videos of one source never straddle a split


def _videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)


def collect(root: Path) -> list[Item]:
    """Videos under root/<real|ai>/<source>/..."""
    out: list[Item] = []
    for sub, label in LABELS:
        for p in _videos(root / sub):
            rel = p.relative_to(root / sub)
            out.append(Item(p, label, rel.parts[0] if len(rel.parts) > 1 else sub))
    return out


def collect_supplied(supplied: Path) -> list[Item]:
    """The original_videos/ and fake_reels/ folders, used only for testing."""
    return [
        Item(p, label, source_group(p.name, label))
        for sub, label in SUPPLIED
        for p in _videos(supplied / sub)
    ]


def holdout(
    items: list[Item], val_share: float = 0.1, seed: int = 0
) -> tuple[list[int], list[int]]:
    """(train, val) indices, taking the same share of every source for validation."""
    if {it.label for it in items} != {0, 1}:
        raise ValueError("Training needs both real and AI videos.")
    rng = np.random.default_rng(seed)
    val: list[int] = []
    for key in sorted({(it.label, it.source) for it in items}):
        idx = [i for i, it in enumerate(items) if (it.label, it.source) == key]
        rng.shuffle(idx)
        val += idx[: round(val_share * len(idx))]
    held = set(val)
    return [i for i in range(len(items)) if i not in held], sorted(val)


def normalise(src: Path, dst: Path) -> None:
    """Same size, frame rate and codec for every video, so format cannot give the class away."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file",
        "-i", str(src), "-t", str(SECONDS), "-an",
        "-vf", "fps=25,scale=320:320:force_original_aspect_ratio=increase,crop=320:320",
        "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", str(dst),
    ]  # fmt: skip
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise DecodeError("The video could not be normalised.") from exc


def read_video(video: Path, scratch: Path) -> FrameStack:
    """The frames the model sees. Training and uploads both come through here."""
    try:
        normalise(video.resolve(), scratch)
        return read_frames(scratch, FRAMES, SIZE)
    finally:
        scratch.unlink(missing_ok=True)


def frames_for(video: Path, cache: Path) -> Path:
    """Path of the cached (FRAMES, SIZE, SIZE, 3) array for one video."""
    cache.mkdir(parents=True, exist_ok=True)
    target = cache_path(cache, video, FRAMES, SIZE)
    if not target.exists():
        frames = read_video(video, target.with_suffix(".norm.mp4"))
        tmp = target.with_suffix(".tmp.npy")
        np.save(tmp, frames, allow_pickle=False)
        tmp.replace(target)
    return target


def prepare(
    items: list[Item], cache: Path, workers: int = 6
) -> tuple[list[Item], list[Path], list[str]]:
    """Cache every video. Unreadable ones are skipped and reported, never fatal."""

    def one(it: Item) -> Path | str:
        try:
            return frames_for(it.path, cache)
        except DecodeError as exc:
            return f"{it.path.name}: {exc.message}"

    cache.mkdir(parents=True, exist_ok=True)
    kept: list[Item] = []
    files: list[Path] = []
    failed: list[str] = []
    with ThreadPoolExecutor(workers) as pool:
        for it, got in zip(items, pool.map(one, items), strict=True):
            if isinstance(got, str):
                failed.append(got)
            else:
                kept.append(it)
                files.append(got)
    return kept, files, failed


def load(path: Path) -> FrameStack:
    """Memory-mapped, so only the pixels that are used are read."""
    out: FrameStack = np.load(path, mmap_mode="r", allow_pickle=False)
    return out
