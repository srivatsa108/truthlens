"""Grad-CAM overlays for the frozen EfficientNet-B0 + linear head model.

Shows which spatial regions of a frame pushed the model's linear score toward its
predicted class (AI when frame_prob >= 0.5, real otherwise). It shows what influenced
the score; it is NOT proof of where a video was manipulated.
The frame is upsampled to CAM_INPUT px first, so the last feature map is 8x8 instead of
5x5 (finer regions). 100% offline; reuses the SHA-256-verified EfficientNet-B0 backbone.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from truthlens.cnn.frames import FrameStack
from truthlens.cnn.pretrained import _MEAN, _STD

CAM_INPUT = 256  # side of the frame fed to the backbone for the heatmap (8x8 map)


def _linear_effective_weights(
    pipe: object, dim: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Extract (w_eff, mean) for the first `dim` features of StandardScaler + LogisticRegression."""
    scaler = pipe.named_steps["scale"]  # type: ignore[attr-defined]
    clf = pipe.named_steps["clf"]  # type: ignore[attr-defined]
    scale = np.maximum(np.asarray(scaler.scale_[:dim], dtype=np.float32), 1e-8)
    mean = np.asarray(scaler.mean_[:dim], dtype=np.float32)
    coef = np.asarray(clf.coef_[0, :dim], dtype=np.float32)
    return np.asarray(coef / scale, dtype=np.float32), mean


def gradcam_overlay(
    features_module: nn.Module,
    frame: NDArray[np.uint8],
    w_eff: NDArray[np.float32],
    dev: torch.device,
    *,
    l2_norm: bool = True,
    toward_ai: bool = True,
    alpha: float = 0.45,
) -> NDArray[np.uint8]:
    """Return an RGB uint8 Grad-CAM heatmap overlay for one (H, W, 3) frame."""
    h, w = frame.shape[:2]
    x = (
        torch.from_numpy(frame.copy()).to(dev).permute(2, 0, 1).unsqueeze(0).float()
        / 255.0
    )
    x = torch.nn.functional.interpolate(
        x, size=(CAM_INPUT, CAM_INPUT), mode="bilinear", align_corners=False
    )
    mean = torch.tensor(_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=dev).view(1, 3, 1, 1)
    xn = (x - mean) / std

    features_module.eval()
    with torch.enable_grad():
        fmap = features_module(xn)  # (1, C, h', w')
        fmap.retain_grad()
        pooled = fmap.mean(dim=(2, 3))  # (1, C)
        if l2_norm:
            pooled = pooled / torch.clamp(pooled.norm(dim=-1, keepdim=True), min=1e-8)
        wt = torch.from_numpy(w_eff).to(dev).view(1, -1)
        score = (pooled * wt).sum()
        if not toward_ai:
            score = -score
        features_module.zero_grad(set_to_none=True)
        score.backward()
        assert fmap.grad is not None
        chan_w = fmap.grad.detach().mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((chan_w * fmap.detach()).sum(dim=1)).squeeze(0)
        cam_np = cam.cpu().numpy().astype(np.float32)

    cam_up = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_LINEAR)
    cam_up = np.maximum(cam_up, 0.0)
    mx = float(cam_up.max())
    if mx > 1e-8:
        cam_up /= mx
    heat_bgr = cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    # Thresholded alpha mask: low-activation areas stay clear (no full-frame blue wash)
    weight = np.clip((cam_up - 0.25) / 0.75, 0.0, 1.0)[..., None] * alpha
    blended = (1.0 - weight) * frame.astype(np.float32) + weight * heat_rgb.astype(
        np.float32
    )
    return np.asarray(np.clip(blended, 0, 255), dtype=np.uint8)


DARK_LIMIT = 0.25
CAPTION_LIMIT = 0.045
SOFT_LIMIT = 35.0


def frame_confounds(frames: FrameStack) -> tuple[float, float, float]:
    """(dark share, caption edge density, median sharpness): known training-data confounds."""
    g = frames.astype(np.float32).mean(axis=-1)
    h, w = g.shape[1], g.shape[2]
    dark_share = float((g < 25.0).mean())
    y0, y1 = int(h * 0.56), int(h * 0.88)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    band = g[:, y0:y1, x0:x1]
    caption_edges = float((np.abs(np.diff(band, axis=2)) > 40.0).mean())
    blur_vars = [float(cv2.Laplacian(f, cv2.CV_32F).var()) for f in g]
    return dark_share, caption_edges, float(np.median(blur_vars))


def has_format_confound(frames: FrameStack) -> bool:
    """True for a dark and/or captioned clip: the look of the AI reels in the training data."""
    dark_share, caption_edges, _ = frame_confounds(frames)
    return dark_share > DARK_LIMIT or caption_edges > CAPTION_LIMIT


def frame_shortcut_warnings(frames: FrameStack) -> list[str]:
    """Flag known training-data confounds on a clip (aggregates only)."""
    dark_share, caption_edges, med_sharp = frame_confounds(frames)
    warnings: list[str] = []
    if caption_edges > CAPTION_LIMIT:
        warnings.append(
            f"High sharp-edge density in the lower caption zone ({caption_edges:.3f}); "
            "burned-in subtitles can bias the score toward AI."
        )
    if dark_share > DARK_LIMIT:
        warnings.append(
            f"Very dark background ({dark_share:.0%} near-black pixels); "
            "most real training clips were brighter studio podcasts."
        )
    if med_sharp < SOFT_LIMIT:
        warnings.append(
            f"Soft or blurry frames (median Laplacian var {med_sharp:.1f}); "
            "heavy blur collapses fine visual detection cues."
        )
    return warnings


def make_gradcam_overlays(
    body: nn.Module,
    pipe: object,
    frames: FrameStack,
    indices: list[int],
    frame_probs: NDArray[np.float64],
    dev: torch.device,
    *,
    l2_norm: bool = True,
) -> dict[int, NDArray[np.uint8]]:
    """Compute Grad-CAM RGB overlays for the selected frame indices."""
    features_module = body[0]  # type: ignore[index]
    # Infer embedding dim from first Sequential conv block output (1280 for EffNet-B0)
    sample_dim = 1280
    w_eff, _ = _linear_effective_weights(pipe, sample_dim)
    out: dict[int, NDArray[np.uint8]] = {}
    for i in indices:
        out[i] = gradcam_overlay(
            features_module,
            frames[i],
            w_eff,
            dev,
            l2_norm=l2_norm,
            toward_ai=bool(frame_probs[i] >= 0.5),
        )
    return out


def rgb_to_jpg_b64(frame: NDArray[np.uint8], quality: int = 85) -> str:
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    return base64.b64encode(buf.tobytes()).decode() if ok else ""
