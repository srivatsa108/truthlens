"""Build the feature table from videos, and the content EDA over it."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import roc_auc_score

from truthlens.docs_util import md_table, update_section
from truthlens.domain.interfaces import AnalysisBackend, LabeledVideo
from truthlens.errors import TruthLensError


def item_key(item: LabeledVideo) -> str:
    return f"{'fake' if item.label else 'real'}/{item.name}"


def extract_table(
    items: list[LabeledVideo],
    backend: AnalysisBackend,
    work_dir: Path,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    workers: int = 4,
    out_name: str = "features.csv",
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Features for every video; a bad file is recorded and skipped, never fatal."""
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    def one(item: LabeledVideo) -> dict[str, Any]:
        out = backend.analyze(item.path, "features")
        return {
            "key": item_key(item),
            "name": item.name,
            "label": item.label,
            **out["features"],
        }

    with ThreadPoolExecutor(workers) as pool:
        futures = [(it, pool.submit(one, it)) for it in items]
        for i, (it, fut) in enumerate(futures):
            if cancelled and cancelled():
                for _, f in futures:
                    f.cancel()
                raise TruthLensError("Cancelled.")
            try:
                rows.append(fut.result())
            except TruthLensError as exc:
                failures.append({"key": item_key(it), "reason": exc.message})
            if progress:
                progress((i + 1) / len(futures), f"features {i + 1}/{len(futures)}")
    df = pd.DataFrame(rows)
    work_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(work_dir / out_name, index=False)
    return df, failures


def feature_columns(df: pd.DataFrame, include_metadata: bool = False) -> list[str]:
    cols = [c for c in df.columns if "." in c and c not in {"key", "name", "label"}]
    return [c for c in cols if include_metadata or not c.startswith("metadata.")]


def family_of(feature: str) -> str:
    return feature.split(".", 1)[0]


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled = (
        np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        if len(a) > 1 and len(b) > 1
        else 0.0
    )
    return float((b.mean() - a.mean()) / pooled) if pooled > 0 else 0.0


def content_eda(df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    """Univariate AUC and effect size per feature, plus data-quality checks."""
    y = df["label"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for f in features:
        v = df[f].to_numpy(dtype=float)
        ok = np.isfinite(v)
        if ok.sum() < 4 or len(set(y[ok].tolist())) < 2:
            rows.append({"feature": f, "auc": float("nan"), "d": 0.0})
            continue
        auc = float(roc_auc_score(y[ok], v[ok]))
        rows.append(
            {
                "feature": f,
                "family": family_of(f),
                "auc": auc,
                "strength": abs(auc - 0.5) * 2,
                "d": cohens_d(v[ok & (y == 0)], v[ok & (y == 1)]),
                "direction": "higher in AI" if auc >= 0.5 else "lower in AI",
                "real_mean": float(v[ok & (y == 0)].mean()),
                "fake_mean": float(v[ok & (y == 1)].mean()),
            }
        )
    x = df[features].to_numpy(dtype=float)
    nan_share = {f: float(np.isnan(x[:, i]).mean()) for i, f in enumerate(features)}
    near_const = [f for i, f in enumerate(features) if np.nanstd(x[:, i]) < 1e-9]
    clusters: dict[int, list[str]] = {}
    keep = [f for f in features if f not in near_const]
    if len(keep) > 2:
        xs = np.nan_to_num(df[keep].to_numpy(dtype=float))
        corr = np.corrcoef(xs, rowvar=False)
        dist = 1 - np.abs(np.nan_to_num(corr))
        iu = np.triu_indices(len(keep), 1)
        link = linkage(dist[iu], "average")
        for f, c in zip(
            keep, fcluster(link, t=0.05, criterion="distance"), strict=True
        ):
            clusters.setdefault(int(c), []).append(f)
    return {
        "rows": sorted(rows, key=lambda r: -(r.get("strength") or 0)),
        "nan_share": nan_share,
        "near_constant": near_const,
        "redundant_clusters": [c for c in clusters.values() if len(c) > 1],
    }


def write_eda_docs(eda: dict[str, Any], docs_dir: Path, n: int) -> None:
    rows = [r for r in eda["rows"] if "family" in r]
    table = md_table(
        ["feature", "univariate AUC", "Cohen's d", "direction"],
        [[r["feature"], r["auc"], r["d"], r["direction"]] for r in rows],
    )
    strong = [r for r in rows if r["strength"] >= 0.3]
    body = [
        "## 2. Content EDA (features only, no metadata)",
        "",
        f"{n} videos. Univariate ROC-AUC treats one feature as a score (0.5 = no signal; "
        "distance from 0.5 is the strength). Cohen's d is the standardised mean gap.",
        "",
        f"- Features with a clear single-feature signal (|AUC-0.5|*2 >= 0.3): **{len(strong)}** of {len(rows)}.",
        f"- Near-constant features: {eda['near_constant'] or 'none'}.",
        f"- Features with missing values: {[f for f, s in eda['nan_share'].items() if s > 0] or 'none'}.",
        f"- Groups of near-duplicate (|r| > 0.95) features: {eda['redundant_clusters'] or 'none'}.",
        "",
        table,
    ]
    update_section(docs_dir / "EVALUATION.md", "eda", "\n".join(body), "# Evaluation")
    by_family: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_family.setdefault(r["family"], []).append(r)
    ev = ["Generated from the content EDA. Strength = |AUC - 0.5| * 2.", ""]
    ev.append(
        md_table(
            [
                "family",
                "best feature",
                "best AUC",
                "median strength",
                "verdict on hypothesis",
            ],
            [
                [
                    fam,
                    best["feature"].split(".", 1)[1],
                    best["auc"],
                    float(np.median([r["strength"] for r in rs])),
                    "supported (single feature)"
                    if best["strength"] >= 0.3
                    else "weak or not supported alone",
                ]
                for fam, rs in sorted(by_family.items())
                for best in [max(rs, key=lambda r: r["strength"])]
            ],
        )
    )
    update_section(docs_dir / "FEATURE_HYPOTHESES.md", "evidence", "\n".join(ev))
