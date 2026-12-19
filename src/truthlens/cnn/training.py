"""Split by source, train the frame CNN, score videos by mean frame probability."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from truthlens.cnn.frames import load_or_extract
from truthlens.cnn.model import FrameCNN
from truthlens.domain.interfaces import LabeledVideo
from truthlens.evaluation.splits import TEST_SOURCES

# Whole sources held out in advance; defined once in `evaluation.splits`.
__all__ = ["TEST_SOURCES", "device", "load_stacks", "predict", "train_model"]


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_stacks(
    items: list[LabeledVideo], cache: Path, n: int, size: int
) -> NDArray[np.uint8]:
    """(videos, n, size, size, 3)"""
    return np.stack([load_or_extract(cache, i.path, n, size) for i in items])


def _augment(x: torch.Tensor, crop: int, train: bool) -> torch.Tensor:
    """x: (B,3,H,W). Random crop + flip + brightness in training, centre crop else."""
    h = x.shape[-1]
    if not train:
        o = (h - crop) // 2
        return x[..., o : o + crop, o : o + crop]
    i, j = (int(v) for v in torch.randint(0, h - crop + 1, (2,)))
    x = x[..., i : i + crop, j : j + crop]
    if torch.rand(1).item() < 0.5:
        x = x.flip(-1)
    gain = 1 + 0.2 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)
    return (x * gain).clamp(0, 1)


def _to_tensor(a: NDArray[np.uint8], dev: torch.device) -> torch.Tensor:
    return torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float() / 255.0


def train_model(
    stacks: NDArray[np.uint8],
    labels: NDArray[np.int_],
    epochs: int,
    crop: int = 128,
    seed: int = 0,
    log: Callable[[str], None] | None = None,
) -> nn.Module:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()
    model = FrameCNN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, total_steps=epochs * (len(stacks) * stacks.shape[1] // 64 + 1)
    )
    n_vid, n_fr = stacks.shape[:2]
    pairs = np.array([(v, f) for v in range(n_vid) for f in range(n_fr)])
    loss_fn = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        rng.shuffle(pairs)
        total = 0.0
        for s in range(0, len(pairs), 64):
            b = pairs[s : s + 64]
            x = _to_tensor(stacks[b[:, 0], b[:, 1]], dev)
            y = torch.from_numpy(labels[b[:, 0]]).float().to(dev)
            loss = loss_fn(model(_augment(x, crop, True)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        if log:
            log(f"epoch {ep + 1}/{epochs} loss {total / len(pairs):.4f}")
    return model


@torch.no_grad()
def predict(
    model: nn.Module, stacks: NDArray[np.uint8], crop: int = 128
) -> NDArray[np.float64]:
    """Mean frame probability per video."""
    model.eval()
    dev = device()
    out = []
    for v in stacks:
        p = torch.sigmoid(model(_augment(_to_tensor(v, dev), crop, False)))
        out.append(float(p.mean()))
    return np.array(out)
