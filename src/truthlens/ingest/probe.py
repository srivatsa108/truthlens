"""ffprobe wrapper: argv list, timeout, strict caps. No shell, no user strings."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from truthlens.config import AppConfig
from truthlens.domain.models import VideoMeta
from truthlens.errors import DecodeError, ValidationFailed


def _fraction(text: str) -> float:
    try:
        num, _, den = text.partition("/")
        return float(num) / float(den) if den and float(den) else float(num)
    except ValueError:
        return 0.0


def probe(path: Path, timeout_s: int) -> VideoMeta:
    """Read container and stream facts; raises DecodeError on unreadable files."""
    argv = [
        "ffprobe", "-v", "error", "-count_packets", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]  # fmt: skip
    try:
        out = subprocess.run(  # noqa: S603
            argv, capture_output=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise DecodeError("Reading the video took too long.") from exc
    if out.returncode != 0:
        raise DecodeError("The video could not be read.")
    try:
        info = json.loads(out.stdout)
    except json.JSONDecodeError as exc:
        raise DecodeError("The video could not be read.") from exc
    streams = info.get("streams", [])
    video = [s for s in streams if s.get("codec_type") == "video"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not video:
        raise DecodeError("No video stream found.")
    v = video[0]
    fmt = info.get("format", {})
    duration = float(fmt.get("duration") or v.get("duration") or 0.0)
    n_frames = int(v.get("nb_read_packets") or v.get("nb_frames") or 0)
    fps = _fraction(v.get("avg_frame_rate", "0/1")) or _fraction(
        v.get("r_frame_rate", "0/1")
    )
    size = int(fmt.get("size") or path.stat().st_size)
    bitrate = float(v.get("bit_rate") or fmt.get("bit_rate") or 0.0)
    if not bitrate and duration:
        bitrate = size * 8 / duration
    return VideoMeta(
        duration_s=duration,
        width=int(v.get("width", 0)),
        height=int(v.get("height", 0)),
        fps=fps,
        n_frames=n_frames or int(round(duration * fps)),
        codec=str(v.get("codec_name", "unknown")),
        bitrate=bitrate,
        size_bytes=size,
        n_video_streams=len(video),
        n_audio_streams=len(audio),
    )


def check_caps(meta: VideoMeta, cfg: AppConfig) -> None:
    """Reject videos that exceed the configured resource caps."""
    lim = cfg.limits
    if meta.n_video_streams != 1 or meta.n_audio_streams > 1:
        raise ValidationFailed("Unexpected number of streams.")
    if meta.width <= 0 or meta.height <= 0 or meta.n_frames <= 0:
        raise ValidationFailed("The video has no readable frames.")
    if (
        max(meta.width, meta.height) > lim.max_width
        or min(meta.width, meta.height) > lim.max_height
    ):
        raise ValidationFailed("The video resolution is above the allowed maximum.")
    if meta.duration_s > lim.max_duration_s:
        raise ValidationFailed("The video is longer than the allowed duration.")
    if meta.n_frames > lim.max_frames:
        raise ValidationFailed("The video has more frames than allowed.")
    min_needed = cfg.ingest.window_len
    if meta.n_frames < min_needed:
        raise ValidationFailed("The video is too short to analyse.")
