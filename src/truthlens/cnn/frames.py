"""Frame cache for the CNN: a fixed number of evenly spaced frames per video."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from truthlens.errors import DecodeError

CNN_FRAMES, CNN_SIZE = 16, 160  # what the shipped model was trained on

FrameStack = NDArray[np.uint8]  # (n, size, size, 3), RGB

_REAL_SRC = re.compile(r"_c\d+$")


def source_group(name: str, label: int) -> str:
    """Source of a video: the original recording (real) or the account (AI).

    Clips of one recording must never straddle a train/validation split.
    """
    stem = name.rsplit(".", 1)[0]
    if label == 0:
        return "real:" + _REAL_SRC.sub("", stem)
    return "ai:" + stem.split("_", 1)[0]


def cache_path(cache_dir: Path, video: Path, n: int, size: int) -> Path:
    """Cache file keyed by content-independent path hash, so names never become paths."""
    st = video.stat()
    tag = f"{video.resolve()}|{st.st_size}|{st.st_mtime_ns}|{n}|{size}"
    return cache_dir / (hashlib.sha256(tag.encode()).hexdigest()[:24] + ".npy")


def read_frames(path: Path, n: int, size: int) -> FrameStack:
    """`n` evenly spaced frames, resized to size x size, RGB."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise DecodeError("The video could not be opened.")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < n:
            raise DecodeError("The video has too few frames.")
        idx = {int(i) for i in np.linspace(0, total - 1, n)}
        out: list[FrameStack] = []
        for i in range(max(idx) + 1):
            if not cap.grab():
                break
            if i in idx:
                ok, frame = cap.retrieve()
                if ok:
                    small = cv2.resize(
                        frame, (size, size), interpolation=cv2.INTER_AREA
                    )
                    out.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(out) < max(2, n // 2):
        raise DecodeError("Too few frames could be decoded.")
    while len(out) < n:  # a few missing frames: repeat the last one
        out.append(out[-1])
    return np.stack(out[:n]).astype(np.uint8)


def load_or_extract(cache_dir: Path, video: Path, n: int, size: int) -> FrameStack:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_path(cache_dir, video, n, size)
    if target.exists():
        return np.load(target, allow_pickle=False)  # type: ignore[no-any-return]
    frames = read_frames(video, n, size)
    tmp = target.with_suffix(".tmp.npy")
    np.save(tmp, frames, allow_pickle=False)
    tmp.replace(target)
    return frames
