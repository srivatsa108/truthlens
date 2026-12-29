"""Collect videos, normalise their format, cache frames, hold some out."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from truthlens.cnn.frames import FrameStack, cache_path, source_group
from truthlens.errors import DecodeError

# The model reads 8 frames. Stored at 8 per second, every 2nd frame spans 2 s.
FRAMES, SIZE, SECONDS = 8, 160, 2
RATE, STRIDE = 8, 2
CACHED = 24  # 3 s per training video, so training can also read faster or slower
WINDOWS, MAX_SECONDS = 3, 30
LONG_WINDOWS = 10  # spread over anything longer than MAX_SECONDS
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


# "scaled": the whole picture, shrunk. "native": the middle at original resolution, so the
# fine traces a generator leaves are not resampled away. Videos under SIZE are enlarged.
_GROW = f"max(1\\,{SIZE}/min(iw\\,ih))"
_PICTURE = {
    False: ("scale=320:320:force_original_aspect_ratio=increase,crop=320:320", "28"),
    True: (f"scale=w=ceil(iw*{_GROW}):h=ceil(ih*{_GROW}),crop={SIZE}:{SIZE}", "18"),
}


def normalise(
    src: Path, dst: Path, seconds: int, start: float = 0.0, native: bool = False
) -> None:
    """Same size, frame rate and codec for every video, so format cannot give the class away."""
    picture, crf = _PICTURE[native]
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file",
        "-ss", f"{start:.3f}", "-i", str(src), "-t", str(seconds), "-an",
        "-vf", f"fps={RATE},{picture}",
        "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p", str(dst),
    ]  # fmt: skip
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise DecodeError("The video could not be normalised.") from exc


def _decode(
    video: Path,
    scratch: Path,
    seconds: int,
    start: float = 0.0,
    native: bool = False,
) -> FrameStack:
    """Every frame of `seconds` from `start`, normalised, at RATE per second."""
    try:
        normalise(video.resolve(), scratch, seconds, start, native)
        cap = cv2.VideoCapture(str(scratch))
        out: list[np.ndarray] = []
        try:
            while len(out) < seconds * RATE:
                ok, frame = cap.read()
                if not ok:
                    break
                small = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                out.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    finally:
        scratch.unlink(missing_ok=True)
    if len(out) < 2:
        raise DecodeError("The video has too few frames.")
    return np.stack(out).astype(np.uint8)


def window(clip: FrameStack, stride: int, start: int = 0) -> FrameStack:
    """FRAMES frames, `stride` apart. Short clips use a smaller step, never a freeze."""
    n = len(clip)
    if n < FRAMES:
        out: FrameStack = np.asarray(clip)[
            np.linspace(0, n - 1, FRAMES).round().astype(int)
        ]
        return out
    stride = max(1, min(stride, (n - 1) // (FRAMES - 1)))
    start = max(0, min(start, n - 1 - stride * (FRAMES - 1)))
    picked: FrameStack = np.asarray(clip)[start : start + stride * FRAMES : stride]
    return picked


def read_video(video: Path, scratch: Path, native: bool = False) -> FrameStack:
    """The stored training frames: up to CACHED of them."""
    return _decode(video, scratch, CACHED // RATE, native=native)


def _spread_windows(
    video: Path, scratch: Path, duration: float
) -> tuple[FrameStack, list[float]]:
    """Seek to evenly spaced places, so a long video is never decoded in full."""
    span = FRAMES * STRIDE // RATE
    stacks: list[FrameStack] = []
    starts: list[float] = []
    for t in np.linspace(0, duration - span - 1, LONG_WINDOWS):
        try:
            clip = _decode(video, scratch, span, float(t))
        except DecodeError:  # the file stops short of the length it claims
            continue
        stacks.append(window(clip, STRIDE))
        starts.append(round(float(t), 3))
    if not stacks:
        raise DecodeError("The video has too few frames.")
    return np.stack(stacks), starts


def read_windows(
    video: Path, scratch: Path, duration: float = 0.0
) -> tuple[FrameStack, list[float]]:
    """Windows spread over the video, and when each one starts."""
    if duration > MAX_SECONDS:
        return _spread_windows(video, scratch, duration)
    clip = _decode(video, scratch, MAX_SECONDS)
    last = len(clip) - 1 - STRIDE * (FRAMES - 1)
    count = 1 if last <= 0 else min(WINDOWS, 1 + last // (FRAMES * STRIDE // 2))
    starts = [int(round(s)) for s in np.linspace(0, max(last, 0), count)]
    stack = np.stack([window(clip, STRIDE, s) for s in starts])
    return stack, [s / RATE for s in starts]


def frames_for(video: Path, cache: Path, native: bool = False) -> Path:
    """Path of the cached (up to CACHED, SIZE, SIZE, 3) array for one video."""
    cache.mkdir(parents=True, exist_ok=True)
    target = cache_path(cache, video, CACHED, SIZE)
    if not target.exists():
        frames = read_video(video, target.with_suffix(".norm.mp4"), native)
        tmp = target.with_suffix(".tmp.npy")
        np.save(tmp, frames, allow_pickle=False)
        tmp.replace(target)
    return target


def prepare(
    items: list[Item], cache: Path, workers: int = 6, native: bool = False
) -> tuple[list[Item], list[Path], list[str]]:
    """Cache every video. Unreadable ones are skipped and reported, never fatal."""

    def one(it: Item) -> Path | str:
        try:
            return frames_for(it.path, cache, native)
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
