"""Frozen pretrained EfficientNet-B0 frame embeddings with SHA-256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn
from torchvision.models import efficientnet_b0

from truthlens.cnn.frames import load_or_extract
from truthlens.cnn.training import device
from truthlens.domain.interfaces import LabeledVideo
from truthlens.errors import IntegrityError, ModelUnavailable

EMBED_DIM = 1280
BACKBONE_FILE = "efficientnet_b0_rwightman-7f5810bc.pth"
BACKBONE_TAG = "effb0_im224_v1"

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_sha256(sums_path: Path, filename: str) -> str:
    if not sums_path.exists():
        raise ModelUnavailable("Pretrained backbone checksum file is missing.")
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == filename:
            return parts[0].lower()
    raise IntegrityError("No checksum entry found for pretrained backbone.")


def load_verified_efficientnet_b0(
    pretrained_dir: Path,
    dev: torch.device | None = None,
) -> nn.Module:
    """Verify SHA-256 of local weights and return a frozen EfficientNet-B0 encoder.

    Input: (B, 3, H, W) float32 normalized with ImageNet stats.
    Output: (B, 1280) float32 embeddings.
    """
    weights_path = pretrained_dir / BACKBONE_FILE
    sums_path = pretrained_dir / "SHA256SUMS"
    if not weights_path.exists():
        raise ModelUnavailable("Pretrained backbone weights are missing.")
    expected = _expected_sha256(sums_path, BACKBONE_FILE)
    actual = _sha256_file(weights_path)
    if actual != expected:
        raise IntegrityError("Pretrained backbone checksum mismatch.")

    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    net = efficientnet_b0(weights=None)
    net.load_state_dict(state_dict, strict=True)
    encoder = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    target_dev = device() if dev is None else dev
    return encoder.to(target_dev)


def _preprocess(
    frames: NDArray[np.uint8], dev: torch.device, img_size: int = 224
) -> torch.Tensor:
    """Convert (T, H, W, 3) uint8 RGB frames to normalized (T, 3, img_size, img_size)."""
    x = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-2] != img_size or x.shape[-1] != img_size:
        x = F.interpolate(
            x,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
    mean = torch.tensor(_IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


def embed_cache_path(cache_dir: Path, video: Path, n: int, size: int) -> Path:
    st = video.stat()
    tag = f"{BACKBONE_TAG}|{video.resolve()}|{st.st_size}|{st.st_mtime_ns}|{n}|{size}"
    return cache_dir / (hashlib.sha256(tag.encode()).hexdigest()[:24] + ".npy")


@torch.no_grad()
def extract_video_embeddings(
    encoder: nn.Module,
    frames: NDArray[np.uint8],
    dev: torch.device,
    img_size: int = 224,
) -> NDArray[np.float32]:
    """Encode (T, H, W, 3) uint8 RGB frames into (T, 1280) float32 embeddings."""
    x = _preprocess(frames, dev, img_size=img_size)
    emb = encoder(x).detach().cpu().numpy().astype(np.float32)
    return emb  # type: ignore[no-any-return]


def load_or_extract_embeddings(
    items: list[LabeledVideo],
    frame_cache: Path,
    emb_cache: Path,
    pretrained_dir: Path,
    n: int = 16,
    size: int = 160,
    img_size: int = 224,
) -> NDArray[np.float32]:
    """Return (videos, n, 1280) float32 embeddings, computing only uncached videos."""
    emb_cache.mkdir(parents=True, exist_ok=True)
    paths = [embed_cache_path(emb_cache, it.path, n, size) for it in items]
    missing = [i for i, p in enumerate(paths) if not p.exists()]
    if missing:
        dev = device()
        encoder = load_verified_efficientnet_b0(pretrained_dir, dev=dev)
        for i in missing:
            frames = load_or_extract(frame_cache, items[i].path, n, size)
            emb = extract_video_embeddings(encoder, frames, dev, img_size=img_size)
            tmp = paths[i].with_suffix(".tmp.npy")
            np.save(tmp, emb, allow_pickle=False)
            tmp.replace(paths[i])
    out = [np.load(p, allow_pickle=False).astype(np.float32) for p in paths]
    return np.stack(out)
