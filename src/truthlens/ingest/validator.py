"""Upload validation: names are data, never paths; magic bytes beat extensions."""

from __future__ import annotations

from pathlib import PurePath

from truthlens.config import AppConfig
from truthlens.errors import PayloadTooLarge, UploadRejected

_MP4_BRANDS_OK = True


def safe_display_name(name: str, max_len: int) -> str:
    """Validate an original file name and return it unchanged (case, spaces kept)."""
    if not name or len(name) > max_len:
        raise UploadRejected("File name is empty or too long.")
    if any(sep in name for sep in ("/", "\\", "\x00")) or name in {".", ".."}:
        raise UploadRejected("File name contains path separators.")
    if any(ord(c) < 32 for c in name):
        raise UploadRejected("File name contains control characters.")
    return name


def extension_of(name: str) -> str:
    return PurePath(name).suffix.lower().lstrip(".")


def has_video_magic(head: bytes) -> bool:
    """mp4/mov carry 'ftyp' (or 'moov'/'wide'/'mdat' atoms) at byte 4; webm is EBML."""
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return True
    return len(head) >= 12 and head[4:8] in {
        b"ftyp",
        b"moov",
        b"wide",
        b"mdat",
        b"free",
    }


def validate_upload(name: str, head: bytes, size: int, cfg: AppConfig) -> str:
    """Return the validated display name or raise. Does not touch the disk."""
    clean = safe_display_name(name, cfg.limits.max_filename_len)
    if extension_of(clean) not in cfg.ingest.extensions:
        raise UploadRejected("Unsupported file type.")
    if size <= 0:
        raise UploadRejected("The file is empty.")
    if size > cfg.limits.max_upload_mb * 1024 * 1024:
        raise PayloadTooLarge("The file is larger than the allowed upload size.")
    if not has_video_magic(head):
        raise UploadRejected("The file content is not a supported video.")
    return clean
