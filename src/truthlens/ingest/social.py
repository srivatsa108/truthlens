"""Fetch a video from a known video site with yt-dlp.

yt-dlp does its own networking, so it is only ever given links to the sites listed
here. Every other link goes through fetch_url, which checks each address itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from truthlens.errors import PayloadTooLarge, UploadRejected

SITES = (
    "youtube.com", "youtu.be", "vimeo.com", "tiktok.com", "instagram.com",
    "x.com", "twitter.com", "facebook.com", "fb.watch", "reddit.com",
)  # fmt: skip
SECONDS = 30  # as much as the upload caps allow
MAX_SOURCE_SECONDS = 1200
_FAILED = (
    "That video could not be downloaded from the site. It may be private, too long "
    "(over 20 minutes) or blocking downloads. Download it yourself and upload the file."
)


def is_site_link(url: str) -> bool:
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return (
        parts.scheme == "https"
        and not parts.username
        and port in (None, 443)
        and any(host == s or host.endswith("." + s) for s in SITES)
    )


def enabled() -> bool:
    """On unless TRUTHLENS_SITE_LINKS=false."""
    return os.environ.get("TRUTHLENS_SITE_LINKS", "true").lower() != "false"


def fetch_site(url: str, dest: Path, max_bytes: int, timeout: int = 120) -> None:
    """Write the first SECONDS of the video on that page to `dest` as MP4."""
    if not enabled() or not is_site_link(url):
        raise UploadRejected("Links from that site are not accepted.")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "video.mp4"
        argv = [
            sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
            "--no-cache-dir", "--no-warnings", "--quiet", "--socket-timeout", "15",
            "--max-filesize", str(max_bytes),
            "--match-filter", f"duration <=? {MAX_SOURCE_SECONDS} & !is_live",
            "-f", "bv*[height<=720][ext=mp4]/b[height<=720][ext=mp4]/b[ext=mp4]",
            "-o", str(raw), "--", url.strip(),
        ]  # fmt: skip
        try:
            done = subprocess.run(
                argv, capture_output=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise UploadRejected(_FAILED) from exc
        if done.returncode != 0 or not raw.exists():
            raise UploadRejected(_FAILED)
        trim = [
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file",
            "-i", str(raw), "-t", str(SECONDS), "-an", "-c:v", "copy", "-f", "mp4", str(dest),
        ]  # fmt: skip
        try:
            subprocess.run(trim, capture_output=True, timeout=timeout, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise UploadRejected(_FAILED) from exc
        if dest.stat().st_size > max_bytes:
            raise PayloadTooLarge("The video is larger than the allowed size.")
