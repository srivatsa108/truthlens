"""Frozen EfficientNet-B0 (ImageNet weights) as a per-frame embedder.

The weight file is fetched once by an admin step and checked against a recorded
SHA-256 before every load. Inference never touches the network.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn
from torchvision.models import efficientnet_b0, vit_b_16  # type: ignore[import-untyped]

from truthlens.cnn.frames import FrameStack
from truthlens.errors import ConfigError

WEIGHTS = "efficientnet_b0_rwightman-7f5810bc.pth"
VIT_WEIGHTS = "vit_b_16_im1k_v1.pth"
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
EMB_DIM = 1280


def _verified_state(
    model_dir: Path, filename: str = WEIGHTS
) -> dict[str, torch.Tensor]:
    path = model_dir / filename
    sums = model_dir / "SHA256SUMS"
    if not path.is_file() or not sums.is_file():
        raise ConfigError("The pretrained weights are missing.")
    want = {ln.split()[1]: ln.split()[0] for ln in sums.read_text().splitlines() if ln}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if want.get(filename) != digest:
        raise ConfigError("The pretrained weights failed the SHA-256 check.")
    state: dict[str, torch.Tensor] = torch.load(
        path, map_location="cpu", weights_only=True
    )
    return state


class FrameEmbedder:
    """(n, H, W, 3) uint8 frames -> (n, 1280) float32 embeddings."""

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        net = efficientnet_b0()
        net.load_state_dict(_verified_state(model_dir))
        self._body: nn.Module = nn.Sequential(net.features, net.avgpool, nn.Flatten())
        self._body.eval().to(device)
        self._dev = device
        self._mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, frames: FrameStack) -> NDArray[np.float32]:
        x = (
            torch.from_numpy(frames.copy()).to(self._dev).permute(0, 3, 1, 2).float()
            / 255.0
        )
        out = self._body((x - self._mean) / self._std)
        return out.cpu().numpy().astype(np.float32)  # type: ignore[no-any-return]


class VitB16Embedder:
    """(n, H, W, 3) uint8 frames -> (n, 768) float32 ViT-B/16 embeddings (224 px)."""

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        net = vit_b_16(weights=None)
        net.load_state_dict(_verified_state(model_dir, VIT_WEIGHTS))
        net.heads = nn.Identity()
        self._body: nn.Module = net.eval().to(device)
        self._dev = device
        self._mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, frames: FrameStack) -> NDArray[np.float32]:
        x = (
            torch.from_numpy(frames.copy()).to(self._dev).permute(0, 3, 1, 2).float()
            / 255.0
        )
        x = F.interpolate(
            x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
        )
        out = self._body((x - self._mean) / self._std)
        return out.cpu().numpy().astype(np.float32)  # type: ignore[no-any-return]
