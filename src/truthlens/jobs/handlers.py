"""Job handlers. Thin: each one calls the same core code the API uses."""

from __future__ import annotations

import csv
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from truthlens.cnnrnn.artifact import KIND, current_kind
from truthlens.errors import ConfigError, ModelFrozen, ModelUnavailable, TruthLensError
from truthlens.jobs.csv_validator import validate_predictions_csv
from truthlens.jobs.runner import Handler, JobContext
from truthlens.modeling import audit as audit_mod
from truthlens.modeling import dataset as dataset_mod
from truthlens.modeling.diagnostics import run_diagnostics, write_model_card
from truthlens.modeling.labels import CsvLabelSource, FolderLabelSource, list_videos
from truthlens.modeling.rigor import run_rigor
from truthlens.modeling.robustness import run_robustness
from truthlens.modeling.training import run_training

if TYPE_CHECKING:
    from truthlens.bootstrap import Deps

BATCH_FOLDERS = {"testdata", "sample"}


def _training_items(deps: Deps) -> list[Any]:
    root = deps.folders()["data"]
    src = FolderLabelSource(
        root / "original_videos", root / "fake_reels", deps.cfg.ingest.extensions
    )
    return list(src.labeled())


def audit_job(deps: Deps, ctx: JobContext) -> dict[str, Any]:
    sample = CsvLabelSource(
        deps.folders()["sample"], deps.cfg.ingest.extensions
    ).labeled()
    res = audit_mod.run_audit(
        _training_items(deps),
        sample,
        deps.cfg,
        deps.work_dir,
        deps.docs_dir,
        ctx.progress,
        ctx.cancelled,
    )
    return {k: v for k, v in res.items() if k not in {"summary"}} | {
        "summary": res.get("summary", {})
    }


def extract_job(deps: Deps, ctx: JobContext) -> dict[str, Any]:
    folder = ctx.params.get("folder", "data")
    if folder not in {"data", "sample"}:
        raise ConfigError("Unknown folder.")
    if folder == "data":
        items = _training_items(deps)
        out = "features.csv"
    else:
        items = list(
            CsvLabelSource(
                deps.folders()["sample"], deps.cfg.ingest.extensions
            ).labeled()
        )
        out = "features_sample.csv"
    if not items:
        raise ConfigError("No videos were found in that folder.")
    df, failures = dataset_mod.extract_table(
        items, deps.backend, deps.work_dir, ctx.progress, ctx.cancelled, out_name=out
    )
    result: dict[str, Any] = {
        "n_ok": int(len(df)),
        "failures": failures,
        "folder": folder,
    }
    if folder == "data" and len(df) >= 8:
        cols = dataset_mod.feature_columns(df)
        eda = dataset_mod.content_eda(df, cols)
        dataset_mod.write_eda_docs(eda, deps.docs_dir, len(df))
        result["eda"] = {"top": eda["rows"][:10], "near_constant": eda["near_constant"],
                         "redundant_clusters": eda["redundant_clusters"]}  # fmt: skip
    return result


def train_job(deps: Deps, ctx: JobContext) -> dict[str, Any]:
    if deps.frozen():
        raise ModelFrozen("The model is frozen; training is disabled.")
    return run_training(
        deps.cfg,
        deps.work_dir,
        deps.docs_dir,
        deps.registry,
        ctx.progress,
        ctx.cancelled,
    )


def _feature_models_only(deps: Deps) -> None:
    if current_kind(deps.registry) == KIND:
        raise ConfigError(
            "This check is for the hand-crafted-feature models. TraceNet is measured "
            "by scripts/train_cnn_rnn.py; see the Results page."
        )


def evaluate_job(deps: Deps, ctx: JobContext) -> dict[str, Any]:
    """Intervals, permutation test, ablation, faithfulness, gallery and model card."""
    _feature_models_only(deps)

    def part(lo: float, hi: float) -> Any:
        return lambda f, m: ctx.progress(lo + (hi - lo) * f, m)

    rigor = run_rigor(
        deps.cfg, deps.work_dir, deps.docs_dir, deps.registry, part(0.0, 0.8)
    )
    diag = run_diagnostics(
        deps.cfg, deps.work_dir, deps.docs_dir, deps.registry, part(0.8, 1.0)
    )
    write_model_card(deps.registry, deps.docs_dir, rigor)
    return {**rigor, "faithfulness": diag["faithfulness"]}


def robustness_job(deps: Deps, ctx: JobContext) -> dict[str, Any]:
    _feature_models_only(deps)
    return run_robustness(
        deps.cfg,
        _training_items(deps),
        deps.backend,
        deps.work_dir,
        deps.docs_dir,
        deps.registry,
        limit=ctx.params.get("limit"),
        progress=ctx.progress,
        cancelled=ctx.cancelled,
    )


def dummy_job(deps: Deps, ctx: JobContext) -> dict[str, Any]:
    """Harmless job used by tests and the UI shell check."""
    n = int(ctx.params.get("steps", 5))
    for i in range(n):
        time.sleep(float(ctx.params.get("delay", 0.05)))
        ctx.progress((i + 1) / n, f"step {i + 1}/{n}")
    return {"steps": n}


def _batch_files(root: Path, folder: str, exts: list[str]) -> list[Path]:
    if folder == "sample":
        out: list[Path] = []
        for sub in (
            sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        ):
            out += list_videos(sub, exts)
        return out
    return list_videos(root, exts)


def batch_job(deps: Deps, ctx: JobContext) -> dict[str, Any]:
    folder = ctx.params.get("folder", "testdata")
    if folder not in BATCH_FOLDERS:
        raise ConfigError("Unknown folder.")
    files = _batch_files(deps.folders()[folder], folder, deps.cfg.ingest.extensions)
    if not files:
        raise ConfigError("No videos were found in that folder.")
    service = deps.service()
    version = service.version  # raises ModelUnavailable when there is no model
    out_dir = deps.work_dir / "batch"
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = out_dir / f"partial_{folder}.json"
    done: dict[str, dict[str, Any]] = {}
    if partial_path.exists():
        saved = json.loads(partial_path.read_text())
        if saved.get("version") == version:
            done = saved["results"]
    names = [f.name for f in files]
    t0 = time.time()
    neutral = deps.cfg.output.neutral

    def score(path: Path) -> dict[str, Any]:
        try:
            return {"status": "ok", "p_fake": service.score_video(path)}
        except TruthLensError as exc:
            return {"status": "failed", "p_fake": neutral, "reason": exc.message}

    todo = [f for f in files if f.name not in done]
    with ThreadPoolExecutor(4) as pool:
        futures = [(f, pool.submit(score, f)) for f in todo]
        for f, fut in futures:
            try:
                ctx.progress(
                    (len(done) + 1) / len(files), f"scored {len(done) + 1}/{len(files)}"
                )
            except Exception:
                for _, other in futures:
                    other.cancel()
                raise
            done[f.name] = fut.result()
            partial_path.write_text(json.dumps({"version": version, "results": done}))

    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["filename", "p_fake"])
    for n in names:
        writer.writerow([n, f"{done[n]['p_fake']:.6f}"])
    text = buf.getvalue()
    problems = validate_predictions_csv(text, names)
    probs = [done[n]["p_fake"] for n in names]
    valid_marker = out_dir / "predictions.valid"
    if not problems:
        (out_dir / "predictions.csv").write_text(text, encoding="utf-8")
        valid_marker.write_text(version)
    elif valid_marker.exists():
        valid_marker.unlink()
    failed = [
        {"name": n, "reason": done[n].get("reason", "")}
        for n in names
        if done[n]["status"] == "failed"
    ]
    spread = {
        "min": min(probs),
        "max": max(probs),
        "distinct": len({round(p, 4) for p in probs}),
    }
    report = {
        "valid": not problems, "problems": problems, "n": len(names), "failed": failed,
        "runtime_s": round(time.time() - t0, 1), "spread": spread, "model_version": version,
        "items": [{"name": n, "status": done[n]["status"], "p_fake": done[n]["p_fake"]} for n in names],
    }  # fmt: skip
    (out_dir / "batch_report.json").write_text(json.dumps(report))
    return report


def build_handlers(deps: Deps) -> dict[str, Handler]:
    def bind(fn: Any) -> Handler:
        return lambda ctx: dict(fn(deps, ctx))

    return {
        "audit": bind(audit_job),
        "extract": bind(extract_job),
        "train": bind(train_job),
        "evaluate": bind(evaluate_job),
        "robustness": bind(robustness_job),
        "batch": bind(batch_job),
        "dummy": bind(dummy_job),
    }


__all__ = ["ModelUnavailable", "build_handlers"]
