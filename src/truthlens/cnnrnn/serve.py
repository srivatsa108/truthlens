"""Score one clip with TraceNet and show where the score came from."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from truthlens.cnn.frames import FrameStack
from truthlens.cnnrnn.evaluate import Platt
from truthlens.cnnrnn.model import TraceNet
from truthlens.cnnrnn.train import CROP


@dataclass(frozen=True)
class TraceScore:
    p_fake: float
    band: tuple[float, float]  # spread over windows, other crops and the mirror image
    frame_probs: NDArray[np.float64]  # first window: score after reading each frame
    attention: NDArray[np.float64]  # first window: how much each frame counted
    window_probs: NDArray[np.float64]  # each window on its own


def _views(frames: FrameStack) -> torch.Tensor:
    """Centre crop first, then the four corners and the mirrored centre."""
    end = frames.shape[1] - CROP
    mid = end // 2
    crops = [
        frames[:, i : i + CROP, j : j + CROP]
        for i, j in ((mid, mid), (0, 0), (0, end), (end, 0), (end, end))
    ]
    crops.append(crops[0][:, :, ::-1])
    batch = torch.from_numpy(np.stack(crops).copy())
    return batch.permute(0, 1, 4, 2, 3).float() / 255.0


@torch.no_grad()
def score(model: TraceNet, platt: Platt, frames: FrameStack) -> TraceScore:
    """`frames` is one window (T, H, W, 3) or several (W, T, H, W, 3)."""
    windows = frames if frames.ndim == 5 else frames[None]
    model.eval()
    logits = np.stack([model(_views(w)).double().numpy() for w in windows])
    centre = logits[:, 0]
    every = platt(logits)
    overall = float(platt(np.array([centre.mean()]))[0])
    h, w = model._states(_views(windows[0])[:1])  # noqa: SLF001 - same package
    running = model.head(h[0]).squeeze(1).double().numpy()
    return TraceScore(
        p_fake=overall,
        band=(min(float(every.min()), overall), max(float(every.max()), overall)),
        frame_probs=platt(running),
        attention=w[0].double().numpy(),
        window_probs=platt(centre),
    )


def heatmaps(
    model: TraceNet, frames: FrameStack, indices: list[int], toward_ai: bool
) -> dict[int, NDArray[np.uint8]]:
    """Grad-CAM on the picture encoder: regions that pushed toward the verdict.

    It shows what influenced the score, not proof of where a video was altered.
    """
    x = _views(frames)[:1]
    kept: list[Any] = []

    def keep(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
        output.retain_grad()
        kept.append(output)

    handle = model.encoder.appearance.register_forward_hook(keep)
    try:
        model.eval()
        with torch.enable_grad():
            logit = model(x.requires_grad_(True))[0]
            (logit if toward_ai else -logit).backward()
    finally:
        handle.remove()
    maps = kept[0].detach()
    weights = kept[0].grad.mean(dim=(2, 3), keepdim=True)
    cams = torch.relu((weights * maps).sum(dim=1)).numpy()
    model.zero_grad(set_to_none=True)
    lo = (frames.shape[1] - CROP) // 2
    top = float(cams.max()) or 1.0
    out: dict[int, NDArray[np.uint8]] = {}
    for i in indices:
        crop = frames[i, lo : lo + CROP, lo : lo + CROP]
        cam = np.clip(cv2.resize(cams[i] / top, (CROP, CROP)), 0.0, 1.0)
        heat = cv2.cvtColor(
            cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO),
            cv2.COLOR_BGR2RGB,
        )
        alpha = np.clip((cam - 0.25) / 0.75, 0.0, 1.0)[..., None] * 0.45
        out[i] = np.asarray((1 - alpha) * crop + alpha * heat, dtype=np.uint8)
    return out
