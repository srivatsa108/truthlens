"""Stress test for the v0003 multiscale recipe (160 px global + 2-crop 224 px).

Trains strictly on the 232 non-TEST_SOURCES videos (no test tuning) and evaluates
the 80 held-out videos under controlled format-only and visual perturbations:
- clean (baseline)
- low_bitrate (real ffmpeg libx264 re-encode to 250 kbps)
- resize_360p (real ffmpeg scale to 360 px short side)
- crop_85pct (centre crop 85%, removes outer borders/overlays)
- grayscale (strips colour/grading)
- hflip (horizontal mirror)

Saves aggregate metrics and deltas to reports/stress_v0003.json.
Never touches testdata/ and never writes or prints video frames.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.crops import Crops, read_square_crops
from truthlens.cnn.detector import concat_multiscale
from truthlens.cnn.frames import FrameStack, read_frames
from truthlens.cnn.pretrained import FrameEmbedder
from truthlens.cnn.training import device
from truthlens.cnn.v3 import compute_metrics, fit_linear_branch
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import heldout_split, labels_of, sources_of

HERE = Path(__file__).resolve().parents[1]
DATA = HERE.parent / "data"
N, GLOB_SIZE, CROP_SIZE = 16, 160, 224
CLIP_LO, CLIP_HI = 0.02, 0.98
FFMPEG_TIMEOUT_S = 60


def _ffmpeg_reencode(src: Path, dst: Path, kind: str) -> None:
    if kind == "low_bitrate":
        args = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-b:v",
            "250k",
            "-maxrate",
            "250k",
            "-bufsize",
            "500k",
            "-pix_fmt",
            "yuv420p",
            str(dst),
        ]
    elif kind == "resize_360p":
        # Preserve aspect ratio with short side = 360 (divisible by 2 for libx264)
        vf = "scale=w='if(lt(iw,ih),360,-2)':h='if(lt(iw,ih),-2,360)'"
        args = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            str(dst),
        ]
    else:
        raise ValueError(f"Unknown ffmpeg perturbation: {kind}")
    subprocess.run(args, check=True, timeout=FFMPEG_TIMEOUT_S, capture_output=True)


def _perturb_frames(frames: NDArray[np.uint8], kind: str) -> NDArray[np.uint8]:
    """Apply an in-memory perturbation to (..., H, W, 3) uint8 RGB images."""
    flat = frames.reshape(-1, *frames.shape[-3:])
    out: list[NDArray[np.uint8]] = []
    for f in flat:
        if kind == "clean":
            out.append(f)
        elif kind == "hflip":
            out.append(np.ascontiguousarray(f[:, ::-1, :]))
        elif kind == "grayscale":
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            out.append(np.stack([g, g, g], axis=-1))
        elif kind == "crop_85pct":
            h, w = f.shape[:2]
            dy, dx = int(round(h * 0.075)), int(round(w * 0.075))
            c = f[dy : h - dy, dx : w - dx]
            out.append(cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA))
        else:
            raise ValueError(f"Unknown frame perturbation: {kind}")
    return np.stack(out).reshape(frames.shape).astype(np.uint8)


def _decode_pair(path: Path) -> tuple[FrameStack, Crops]:
    return (
        read_frames(path, N, GLOB_SIZE),
        read_square_crops(path, N, CROP_SIZE),
    )


def _embed_pairs(
    embedder: FrameEmbedder, pairs: list[tuple[FrameStack, Crops]]
) -> NDArray[np.float64]:
    eg_list: list[NDArray[np.float32]] = []
    ec_list: list[NDArray[np.float32]] = []
    for fr, cr in pairs:
        eg_list.append(embedder.embed(fr))
        n_fr, n_cr, sz, _, ch = cr.shape
        ec = (
            embedder.embed(cr.reshape(-1, sz, sz, ch))
            .reshape(n_fr, n_cr, -1)
            .mean(axis=1)
            .astype(np.float32)
        )
        ec_list.append(ec)
    return concat_multiscale(
        np.stack(eg_list), np.stack(ec_list), l2_norm=True, include_temporal=False
    )


def _load_video_pairs(paths: list[Path], kind: str) -> list[tuple[FrameStack, Crops]]:
    with tempfile.TemporaryDirectory(prefix="truthlens_stress_") as td:
        tmp_dir = Path(td)

        def one(idx_path: tuple[int, Path]) -> tuple[FrameStack, Crops]:
            idx, src = idx_path
            dst = tmp_dir / f"v_{idx:04d}.mp4"
            _ffmpeg_reencode(src, dst, kind)
            return _decode_pair(dst)

        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(one, enumerate(paths)))


def main() -> int:
    t0 = time.time()
    items = load_items(DATA, load_config())
    y = labels_of(items)
    src = sources_of(items)
    train, test = heldout_split(items)
    yt = y[test]

    # Train exact v0003 recipe strictly on the 232 non-TEST_SOURCES videos
    emb_v3 = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    emb_v4 = np.load(
        HERE / "features_cache" / "cnn_emb_effb0_2crop224.npy", allow_pickle=False
    )
    x_all = concat_multiscale(emb_v3, emb_v4, l2_norm=True, include_temporal=False)
    br = fit_linear_branch(
        x_all[train],
        y[train],
        [src[int(i)] for i in train],
        scaler_kind="standard",
        source_balanced=True,
        calibrate=True,
        seed=0,
    )
    print(
        f"trained v0003 multiscale head on train={len(train)} "
        f"(alpha={br.best_alpha}, platt={br.platt})",
        flush=True,
    )

    test_paths = [items[int(i)].path for i in test]
    with ThreadPoolExecutor(max_workers=4) as pool:
        clean_pairs = list(pool.map(_decode_pair, test_paths))

    embedder = FrameEmbedder(HERE / "models" / "pretrained", device())

    kinds = [
        "clean",
        "low_bitrate",
        "resize_360p",
        "crop_85pct",
        "grayscale",
        "hflip",
    ]
    results: dict[str, dict[str, object]] = {}
    base_auc = 0.0
    base_acc = 0.0
    p_clean: NDArray[np.float64] | None = None

    print(
        f"\n{'perturbation':14s} | {'AUC':>5s} {'dAUC':>6s} | {'Acc@.5':>6s} {'dAcc':>6s} "
        f"| {'Brier':>5s} | {'R/A mean':>11s} | {'flip%':>6s}",
        flush=True,
    )
    for kind in kinds:
        if kind == "clean":
            pairs = clean_pairs
        elif kind in {"low_bitrate", "resize_360p"}:
            pairs = _load_video_pairs(test_paths, kind)
        else:
            pairs = [
                (_perturb_frames(fr, kind), _perturb_frames(cr, kind))
                for fr, cr in clean_pairs
            ]
        xp = _embed_pairs(embedder, pairs)
        p = np.clip(br.predict(xp, calibrate=True), CLIP_LO, CLIP_HI)
        m = compute_metrics(yt, p)
        if kind == "clean":
            base_auc, base_acc, p_clean = m.auc, m.acc, p
        assert p_clean is not None
        d_auc = m.auc - base_auc
        d_acc = m.acc - base_acc
        flips = float(np.mean((p >= 0.5) != (p_clean >= 0.5))) * 100.0
        results[kind] = {
            "auc": round(m.auc, 4),
            "delta_auc": round(d_auc, 4),
            "acc": round(m.acc, 4),
            "delta_acc": round(d_acc, 4),
            "brier": round(m.brier, 4),
            "logloss": round(m.logloss, 4),
            "real_mean": round(m.real_mean, 4),
            "ai_mean": round(m.ai_mean, 4),
            "mean_abs_dp": round(float(np.mean(np.abs(p - p_clean))), 4),
            "verdict_flip_pct": round(flips, 2),
        }
        print(
            f"{kind:14s} | {m.auc:5.3f} {d_auc:+6.3f} | {m.acc:6.3f} {d_acc:+6.3f} "
            f"| {m.brier:5.3f} | {m.real_mean:5.3f}/{m.ai_mean:5.3f} | {flips:5.1f}%",
            flush=True,
        )

    out_path = HERE / "reports" / "stress_v0003.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "v0003 (efficientnet_b0 multiscale 160px + 2-crop 224px, train=232, test=80)",
        "baseline": "clean",
        "elapsed_s": round(time.time() - t0, 1),
        "perturbations": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nsaved {out_path} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
