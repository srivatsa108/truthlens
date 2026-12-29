"""Decoding worker. Runs in its own process with resource limits.

Usage: python -m truthlens.worker <mode> <video-path>
Modes: features (cached, for batch and training), detect (features plus
thumbnails and per-frame stats), stability (features of mild perturbed copies),
tracenet_frames (the frames the TraceNet model reads), tracenet_image (one photo).
Prints one JSON object to stdout and nothing else.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

# A small file can claim a huge picture; OpenCV refuses anything over this.
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(40_000_000)

import cv2
import numpy as np

from truthlens.cnnrnn.data import SIZE, read_windows
from truthlens.config import AppConfig, Settings, load_config
from truthlens.domain.models import Frame, SampledVideo
from truthlens.errors import DecodeError, TruthLensError
from truthlens.features import registry
from truthlens.features.base import gray
from truthlens.features.pipeline import FeaturePipeline
from truthlens.ingest.probe import check_caps, probe

THUMB = (108, 192)


def frame_stats(frame: Frame) -> dict[str, float]:
    g = gray(frame)
    resid = g - cv2.GaussianBlur(g, (0, 0), 1.2)
    return {
        "sharpness": float(np.log(cv2.Laplacian(g, cv2.CV_32F).var() + 1e-6)),
        "noise": float(resid.std()),
        "brightness": float(g.mean()),
    }


def thumb_b64(frame: Frame) -> str:
    small = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def perturbations(video: SampledVideo) -> list[tuple[str, SampledVideo]]:
    """Mild, deterministic copies: crop, blur, recompress."""

    def apply(fn: Any) -> SampledVideo:
        return SampledVideo(
            [fn(f) for f in video.spatial],
            [[fn(f) for f in w] for w in video.windows],
            video.meta,
        )

    def crop(f: Frame) -> Frame:
        h, w = f.shape[:2]
        dh, dw = int(h * 0.05), int(w * 0.05)
        out: Frame = cv2.resize(
            f[dh : h - dh, dw : w - dw], (w, h), interpolation=cv2.INTER_AREA
        )
        return out

    def blur(f: Frame) -> Frame:
        out: Frame = cv2.GaussianBlur(f, (0, 0), 0.8)
        return out

    def recompress(f: Frame) -> Frame:
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 60])
        if not ok:
            return f
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return f if decoded is None else np.asarray(decoded, dtype=np.uint8)

    return [
        ("crop 5%", apply(crop)),
        ("slight blur", apply(blur)),
        ("recompress", apply(recompress)),
    ]


def tracenet_frames(path: Path, cfg: AppConfig) -> dict[str, Any]:
    """Probe, enforce the upload caps, then decode the model's frames."""
    meta = probe(path, cfg.limits.ffprobe_timeout_s)
    check_caps(meta, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        frames, starts = read_windows(path, Path(tmp) / "norm.mp4", meta.duration_s)
    return {
        "video_info": asdict(meta),
        "starts": starts,
        "shape": list(frames.shape),
        "frames_b64": base64.b64encode(frames.tobytes()).decode(),
    }


def tracenet_image(path: Path) -> dict[str, Any]:
    """Decode one photo to the model's square input."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise DecodeError("The image could not be decoded.")
    h, w = bgr.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    square = cv2.cvtColor(bgr[y : y + side, x : x + side], cv2.COLOR_BGR2RGB)
    small = cv2.resize(square, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return {
        "width": w,
        "height": h,
        "frame_b64": base64.b64encode(small.tobytes()).decode(),
    }


def run(mode: str, path: Path, cfg: AppConfig, settings: Settings) -> dict[str, Any]:
    if mode == "tracenet_frames":
        return tracenet_frames(path, cfg)
    if mode == "tracenet_image":
        return tracenet_image(path)
    extractors = registry.build(cfg.features.enabled, cfg.features.use_metadata)
    cache = settings.cache_dir if mode == "features" else None
    pipe = FeaturePipeline(cfg, extractors, cache)
    if mode == "features":
        fv = pipe.run(path)
        return {"features": fv.values}
    video = pipe.prepare(path)
    if mode == "detect":
        fv = pipe.run_on_video(video)
        return {
            "features": fv.values,
            "meta": asdict(video.meta) if video.meta else {},
            "frame_stats": [frame_stats(f) for f in video.spatial],
            "thumbs": [thumb_b64(f) for f in video.spatial],
        }
    if mode == "stability":
        return {
            "variants": [
                {"name": name, "features": pipe.run_on_video(v).values}
                for name, v in perturbations(video)
            ]
        }
    raise ValueError("unknown mode")


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in {
        "features",
        "detect",
        "stability",
        "tracenet_frames",
        "tracenet_image",
    }:
        print(json.dumps({"error": "bad arguments"}))
        return 2
    try:
        out = run(argv[1], Path(argv[2]), load_config(), Settings())
    except TruthLensError as exc:
        print(json.dumps({"error": exc.message, "code": exc.code}))
        return 1
    except Exception:  # noqa: BLE001 - never leak details from the decoder
        print(
            json.dumps(
                {"error": "The video could not be processed.", "code": "decode_error"}
            )
        )
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
