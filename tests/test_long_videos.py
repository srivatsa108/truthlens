"""Longer videos are sampled from start to end, not only their first 30 seconds."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from truthlens.cnnrnn.data import FRAMES, SIZE, read_windows
from truthlens.config import load_config
from truthlens.domain.models import VideoMeta
from truthlens.errors import ValidationFailed
from truthlens.ingest.probe import check_caps


def _clip(path: Path, seconds: int) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc=size=160x120:rate=8:duration={seconds}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    return path


def test_long_video_is_sampled_to_the_end(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "long.mp4", 90)
    frames, starts = read_windows(clip, tmp_path / "n.mp4", duration=90.0)
    assert frames.shape == (10, FRAMES, SIZE, SIZE, 3)
    assert starts[0] == 0.0
    assert 85.0 <= starts[-1] <= 88.0


def test_short_video_is_sampled_as_before(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "short.mp4", 10)
    frames, starts = read_windows(clip, tmp_path / "n.mp4", duration=10.0)
    assert len(frames) == 3
    assert starts[-1] == 8.125  # as before long videos were added


def test_overstated_duration_keeps_the_readable_windows(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "cut.mp4", 40)
    frames, starts = read_windows(clip, tmp_path / "n.mp4", duration=400.0)
    assert len(frames) == len(starts) >= 1


def test_shipped_limits_allow_long_videos() -> None:
    lim = load_config(Path("config/truthlens.toml")).limits
    # No practical length limit: the file size cap is what bounds a request.
    assert (lim.max_upload_mb, lim.max_duration_s) == (2048, 86400.0)
    assert lim.max_frames >= 86400 * 60


def test_a_configured_length_cap_is_still_enforced() -> None:
    cfg = load_config(Path("config/truthlens.toml"))
    meta = VideoMeta(
        duration_s=cfg.limits.max_duration_s + 1, width=64, height=64, fps=1,
        n_frames=100, codec="h264", bitrate=1.0, size_bytes=1,
        n_video_streams=1, n_audio_streams=0,
    )  # fmt: skip
    with pytest.raises(ValidationFailed, match="longer"):
        check_caps(meta, cfg)
