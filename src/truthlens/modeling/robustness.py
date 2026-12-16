"""Robustness: re-score perturbed copies of held-out videos and report the AUC drop."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from truthlens.config import AppConfig
from truthlens.docs_util import md_table, update_section
from truthlens.domain.interfaces import AnalysisBackend, LabeledVideo
from truthlens.errors import TruthLensError
from truthlens.modeling import trainer as T
from truthlens.modeling.cv import grouped_splits, safe_auc
from truthlens.modeling.dataset import item_key
from truthlens.modeling.store import ModelRegistry
from truthlens.modeling.training import load_training_table, matrix

# Each perturbation is an ffmpeg argv fragment (no shell, no user text).
PERTURBATIONS: dict[str, list[str]] = {
    "low-bitrate re-encode": ["-c:v", "libx264", "-b:v", "250k", "-an"],
    "resize to 75%": [
        "-vf",
        "scale=trunc(iw*0.75/2)*2:trunc(ih*0.75/2)*2",
        "-c:v",
        "libx264",
        "-an",
    ],
    "centre crop 90%": [
        "-vf",
        "crop=trunc(iw*0.9/2)*2:trunc(ih*0.9/2)*2",
        "-c:v",
        "libx264",
        "-an",
    ],
    "blur": ["-vf", "gblur=sigma=1.5", "-c:v", "libx264", "-an"],
    "added noise": ["-vf", "noise=alls=12:allf=t", "-c:v", "libx264", "-an"],
}


def _score(
    backend: AnalysisBackend,
    path: Path,
    model: Any,
    cols: list[str],
    fill: np.ndarray,
) -> float:
    feats = backend.analyze(path, "features")["features"]
    vec = np.array([feats.get(c, np.nan) for c in cols], dtype=float)
    vec = np.where(np.isfinite(vec), vec, fill)
    return float(model.predict_proba(vec.reshape(1, -1))[0, 1])


def perturb(src: Path, dst: Path, args: list[str], timeout_s: int = 120) -> None:
    argv = ["ffmpeg", "-v", "error", "-y", "-i", str(src), *args, str(dst)]
    subprocess.run(argv, check=True, capture_output=True, timeout=timeout_s)  # noqa: S603


def run_robustness(
    cfg: AppConfig,
    items: list[LabeledVideo],
    backend: AnalysisBackend,
    work_dir: Path,
    docs_dir: Path,
    registry: ModelRegistry,
    limit: int | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    df = load_training_table(work_dir, cfg)
    x, y, g, cols = matrix(df, cfg)
    by_key = {item_key(it): it for it in items}
    manifest = registry.current_manifest()
    name, params = manifest["model_name"], manifest["params"]
    n_splits = max(
        2, min(cfg.cv.n_splits, len(set(g.tolist())), int(np.bincount(y).min()))
    )
    folds = grouped_splits(y, g, n_splits, 1, cfg.cv.seed)[0]
    rng = np.random.default_rng(cfg.cv.seed)
    allowed = np.ones(len(y), dtype=bool)
    if limit is not None and limit < len(y):
        allowed[:] = False
        allowed[rng.choice(len(y), size=limit, replace=False)] = True
    tmp = Path(tempfile.mkdtemp(prefix="tl_robust_", dir=work_dir))
    scores: dict[str, np.ndarray] = {
        p: np.full(len(y), np.nan) for p in ["original", *PERTURBATIONS]
    }
    try:
        total = sum(int(allowed[te].sum()) for _, te in folds) * (
            len(PERTURBATIONS) + 1
        )
        done = 0
        for tr, te in folds:
            model = T.make_model(name, params, cfg.cv.seed, cfg.model.n_estimators)
            model.fit(x[tr], y[tr])
            for i in te:
                if not allowed[i]:
                    continue
                if cancelled and cancelled():
                    raise TruthLensError("Cancelled.")
                src = by_key[df["key"].iloc[int(i)]].path
                variants = {"original": src}
                for pname, args in PERTURBATIONS.items():
                    dst = tmp / f"v{int(i)}_{abs(hash(pname)) % 10**6}.mp4"
                    try:
                        perturb(src, dst, args)
                        variants[pname] = dst
                    except (subprocess.SubprocessError, OSError):
                        continue

                med = np.median(x[tr], axis=0)
                with ThreadPoolExecutor(3) as pool:
                    futs = {
                        k: pool.submit(_score, backend, v, model, cols, med)
                        for k, v in variants.items()
                    }
                    for k, fut in futs.items():
                        with contextlib.suppress(TruthLensError):
                            scores[k][i] = fut.result()
                for p in variants.values():
                    if p != src:
                        p.unlink(missing_ok=True)
                done += len(PERTURBATIONS) + 1
                if progress:
                    progress(min(done / max(total, 1), 0.99), f"scored {done}/{total}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    base_ok = ~np.isnan(scores["original"])
    base_auc = safe_auc(y[base_ok], scores["original"][base_ok])
    rows: list[dict[str, Any]] = []
    for pname in PERTURBATIONS:
        ok = base_ok & ~np.isnan(scores[pname])
        auc = safe_auc(y[ok], scores[pname][ok]) if ok.sum() > 3 else float("nan")
        rows.append(
            {
                "perturbation": pname,
                "n": int(ok.sum()),
                "auc": auc,
                "drop": base_auc - auc,
            }
        )
    result = {"baseline_auc": base_auc, "n": int(base_ok.sum()), "rows": rows}
    body = [
        "## 6. Robustness to re-encoding and edits",
        "",
        f"Held-out videos ({result['n']}) were re-scored by their out-of-fold model after each "
        f"perturbation. Baseline AUC on the same videos: {base_auc:.3f}. A fake that fools the "
        "detector after one re-encode is a finding to state, not hide.",
        "",
        md_table(
            ["perturbation", "videos", "AUC", "drop vs baseline"],
            [[r["perturbation"], r["n"], r["auc"], r["drop"]] for r in rows],
        ),
    ]
    update_section(
        docs_dir / "EVALUATION.md", "robustness", "\n".join(body), "# Evaluation"
    )
    if progress:
        progress(1.0, "done")
    return result
