"""Task 3: Format normalisation check (720p short side, 25 fps, 1.5 Mbps in temp dir).

Never modifies data/ and never touches testdata/. Re-encodes each training video
into a temp directory, decodes 16 frames (160 px global), embeds with frozen
EfficientNet-B0, scores with the v0003 source-balanced recipe, and compares
against raw un-normalised 160 px embeddings. Saves reports/exp_task3_format_norm.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.frames import read_frames
from truthlens.cnn.pretrained import FrameEmbedder
from truthlens.cnn.training import device
from truthlens.cnn.v3 import compute_metrics, fit_linear_branch, pool_embeddings
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    sources_of,
)
from truthlens.modeling.cv import mean_std, safe_auc

HERE = Path(__file__).resolve().parents[1]
N, SIZE = 16, 160
CLIP_LO, CLIP_HI = 0.02, 0.98


def _normalise_one(args: tuple[Path, Path]) -> NDArray[np.uint8]:
    src, dst = args
    vf = "scale=w='if(lt(iw,ih),720,-2)':h='if(lt(iw,ih),-2,720)',fps=25"
    cmd = [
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
        "ultrafast",
        "-b:v",
        "1500k",
        "-maxrate",
        "1500k",
        "-bufsize",
        "3000k",
        "-pix_fmt",
        "yuv420p",
        str(dst),
    ]
    subprocess.run(cmd, check=True, timeout=60, capture_output=True)
    return read_frames(dst, N, SIZE)


def _score(
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    src: list[str],
    train: NDArray[np.int_],
    test: NDArray[np.int_],
    folds: list[tuple[NDArray[np.int_], NDArray[np.int_]]],
    notes: str,
) -> dict[str, object]:
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(folds):
        br = fit_linear_branch(
            x[tr],
            y[tr],
            [src[int(i)] for i in tr],
            source_balanced=True,
            calibrate=True,
            seed=k,
        )
        oof[te] = np.clip(br.predict(x[te], calibrate=True), CLIP_LO, CLIP_HI)
    br_h = fit_linear_branch(
        x[train],
        y[train],
        [src[int(i)] for i in train],
        source_balanced=True,
        calibrate=True,
        seed=0,
    )
    held = np.clip(br_h.predict(x[test], calibrate=True), CLIP_LO, CLIP_HI)
    rot_aucs = [safe_auc(y[te], oof[te]) for _, te in folds]
    rot_accs = [float(np.mean((oof[te] >= 0.5) == y[te])) for _, te in folds]
    m, s = mean_std(rot_aucs)
    om = compute_metrics(y, oof)
    hm = compute_metrics(y[test], held)
    return {
        "heldout_auc": round(hm.auc, 4),
        "heldout_acc": round(hm.acc, 4),
        "rotation_aucs": [round(a, 4) for a in rot_aucs],
        "rotation_mean": round(m, 4),
        "rotation_std": round(s, 4),
        "rotation_accs": [round(a, 4) for a in rot_accs],
        "oof_brier": round(om.brier, 4),
        "notes": notes,
    }


def main() -> int:
    t0 = time.time()
    items = load_items(HERE.parent / "data", load_config())
    y, src = labels_of(items), sources_of(items)
    train, test = heldout_split(items)
    folds = rotation_folds(items)

    emb_cache = HERE / "features_cache" / "cnn_emb_effb0_norm720p.npy"
    if emb_cache.exists():
        emb_norm = np.load(emb_cache, allow_pickle=False)
    else:
        embedder = FrameEmbedder(HERE / "models" / "pretrained", device())
        rows: list[NDArray[np.float32]] = []
        with tempfile.TemporaryDirectory(prefix="truthlens_norm_") as td:
            tdir = Path(td)
            jobs = [(it.path, tdir / f"n_{i:04d}.mp4") for i, it in enumerate(items)]
            with ThreadPoolExecutor(max_workers=6) as pool:
                for k, fr in enumerate(pool.map(_normalise_one, jobs)):
                    rows.append(embedder.embed(fr))
                    if k % 60 == 0:
                        print(f"  norm720p {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        emb_norm = np.stack(rows).astype(np.float32)
        np.save(emb_cache, emb_norm, allow_pickle=False)

    e_raw = np.load(HERE / "features_cache" / "cnn_emb_effb0.npy", allow_pickle=False)
    out = {
        "raw_160px_effb0": _score(
            pool_embeddings(e_raw, l2_norm=True),
            y,
            src,
            train,
            test,
            folds,
            "Un-normalised raw training videos (160 px global)",
        ),
        "norm720p_25fps_1.5m_effb0": _score(
            pool_embeddings(emb_norm, l2_norm=True),
            y,
            src,
            train,
            test,
            folds,
            "Re-encoded to 720p short side, 25 fps, 1.5 Mbps before extraction",
        ),
    }
    dest = HERE / "reports" / "exp_task3_format_norm.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(
            f"  {k:28s} | heldAUC={r['heldout_auc']:.3f} heldAcc={r['heldout_acc']:.3f} "
            f"| rot={r['rotation_mean']:.3f}±{r['rotation_std']:.3f} | brier={r['oof_brier']:.3f}",
            flush=True,
        )
    print(f"saved {dest} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
