"""Statistical rigour: repeated CV with intervals, permutation test, LOGO, ablation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from truthlens.config import AppConfig  # noqa: E402
from truthlens.docs_util import md_table, update_section  # noqa: E402
from truthlens.modeling import trainer as T  # noqa: E402
from truthlens.modeling.cv import (  # noqa: E402
    bootstrap_ci,
    check_split_integrity,
    cross_val_oof,
    grouped_splits,
    mean_std,
    safe_auc,
)
from truthlens.modeling.dataset import family_of  # noqa: E402
from truthlens.modeling.store import ModelRegistry  # noqa: E402
from truthlens.modeling.training import load_training_table, matrix  # noqa: E402


def _cell(kind: str) -> Callable[[NDArray[np.int_], NDArray[np.float64]], float]:
    def f(y: NDArray[np.int_], p: NDArray[np.float64]) -> float:
        pred = p >= 0.5
        return float(
            {
                "tp": (pred & (y == 1)).sum(),
                "fp": (pred & (y == 0)).sum(),
                "tn": (~pred & (y == 0)).sum(),
                "fn": (~pred & (y == 1)).sum(),
            }[kind]
        )

    return f


def run_rigor(
    cfg: AppConfig,
    work_dir: Path,
    docs_dir: Path,
    registry: ModelRegistry,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    def step(f: float, m: str) -> None:
        if progress:
            progress(f, m)

    df = load_training_table(work_dir, cfg)
    x, y, g, cols = matrix(df, cfg)
    cur = registry.current()
    manifest = registry.manifest(cur) if cur else {}
    name = manifest.get("model_name", "rf")
    params = manifest.get("params", T.default_params(name))
    factory = T.factory_for(name, params, cfg, cfg.cv.seed)
    n_splits = max(
        2, min(cfg.cv.n_splits, len(set(g.tolist())), int(np.bincount(y).min()))
    )
    reps = grouped_splits(y, g, n_splits, cfg.cv.n_repeats, cfg.cv.seed + 100)
    check_split_integrity(reps, g)

    step(0.05, "repeated grouped CV")
    oof, folds = cross_val_oof(factory, x, y, reps)
    pooled = oof.mean(axis=0)
    rep_aucs = [safe_auc(y, oof[r]) for r in range(oof.shape[0])]
    nb = cfg.rigor.n_bootstrap
    auc = bootstrap_ci(y, pooled, safe_auc, nb, cfg.cv.seed, g)
    pr = bootstrap_ci(
        y, pooled, lambda a, b: float(average_precision_score(a, b)), nb, cfg.cv.seed, g
    )
    cells = {
        k: bootstrap_ci(y, pooled, _cell(k), nb, cfg.cv.seed, g)
        for k in ("tp", "fp", "tn", "fn")
    }

    step(0.35, "permutation test")
    rng = np.random.default_rng(cfg.cv.seed)
    real = mean_std(rep_aucs)[0]
    perm_reps = grouped_splits(y, g, n_splits, 1, cfg.cv.seed + 7)
    perm = []
    for i in range(cfg.rigor.n_permutations):
        yp = rng.permutation(y)
        o, _ = cross_val_oof(factory, x, yp, perm_reps)
        perm.append(safe_auc(yp, o[0]))
        step(0.35 + 0.25 * i / cfg.rigor.n_permutations, f"permutation {i + 1}")
    p_value = float((1 + sum(a >= real for a in perm)) / (1 + len(perm)))

    step(0.6, "leave-one-group-out")
    logo: list[dict[str, Any]] = []
    sizes = sorted(set(g.tolist()), key=lambda k: -int((g == k).sum()))[:5]
    for gid in sizes:
        te = np.where(g == gid)[0]
        tr = np.where(g != gid)[0]
        if len(set(y[tr].tolist())) < 2:
            continue
        m = factory()
        m.fit(x[tr], y[tr])
        p = m.predict_proba(x[te])[:, 1]
        both = len(set(y[te].tolist())) == 2
        logo.append(
            {
                "group": int(gid),
                "n": int(len(te)),
                "fake_share": float(y[te].mean()),
                "auc": safe_auc(y[te], p) if both else None,
                "accuracy": float(((p >= 0.5) == y[te]).mean()),
            }
        )

    step(0.7, "feature-family ablation")
    fams = sorted({family_of(c) for c in cols})
    abl_reps = grouped_splits(y, g, n_splits, 2, cfg.cv.seed + 200)
    _, base = cross_val_oof(factory, x, y, abl_reps)
    base_m = mean_std(base)[0]
    ablation: dict[str, dict[str, float]] = {}
    for i, fam in enumerate(fams):
        keep = [j for j, c in enumerate(cols) if family_of(c) != fam]
        if not keep:
            continue
        _, fa = cross_val_oof(factory, x[:, keep], y, abl_reps)
        _, alone = cross_val_oof(
            factory, x[:, [j for j in range(len(cols)) if j not in keep]], y, abl_reps
        )
        ablation[fam] = {
            "auc_without": mean_std(fa)[0],
            "drop": base_m - mean_std(fa)[0],
            "auc_alone": mean_std(alone)[0],
        }
        step(0.7 + 0.25 * (i + 1) / len(fams), f"ablation {fam}")

    result = {
        "model": name,
        "repeat_aucs": rep_aucs,
        "auc": auc, "pr_auc": pr, "cells": cells,
        "permutation": {"p_value": p_value, "null_mean": float(np.mean(perm)), "n": len(perm), "real_auc": real},
        "logo": logo,
        "ablation": ablation,
        "ablation_baseline": base_m,
    }  # fmt: skip
    write_rigor_docs(result, docs_dir)
    step(1.0, "done")
    return result


def write_rigor_docs(r: dict[str, Any], docs_dir: Path) -> None:
    def fmt(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.3f} (95% CI {t[1]:.3f} to {t[2]:.3f})"

    lines = [
        "## 4. Statistical rigour",
        "",
        f"Model: {r['model']}. All intervals are group-aware bootstrap 95% intervals.",
        "",
        f"- ROC-AUC, repeated grouped CV (averaged out-of-fold): {fmt(r['auc'])}. "
        f"Per-repeat: {[round(a, 3) for a in r['repeat_aucs']]}.",
        f"- PR-AUC: {fmt(r['pr_auc'])}.",
        "- Confusion matrix at 0.5 (counts, with intervals): "
        + ", ".join(f"{k.upper()} {fmt(v)}" for k, v in r["cells"].items()),
        f"- Permutation test ({r['permutation']['n']} label shuffles): real AUC "
        f"{r['permutation']['real_auc']:.3f} versus null mean {r['permutation']['null_mean']:.3f}; "
        f"p = {r['permutation']['p_value']:.3f}.",
        "",
        "### Leave-one-group-out (largest groups)",
        "",
        md_table(
            ["group", "videos", "AI share", "AUC", "accuracy at 0.5"],
            [
                [
                    d["group"],
                    d["n"],
                    d["fake_share"],
                    "n/a (one class)" if d["auc"] is None else d["auc"],
                    d["accuracy"],
                ]
                for d in r["logo"]
            ],
        ),
        "",
        "### Feature-family ablation",
        "",
        f"Baseline grouped-CV AUC with all families: {r['ablation_baseline']:.3f}.",
        "",
        md_table(
            ["family removed", "AUC without", "drop", "AUC of family alone"],
            [
                [k, v["auc_without"], v["drop"], v["auc_alone"]]
                for k, v in r["ablation"].items()
            ],
        ),
    ]
    update_section(
        docs_dir / "EVALUATION.md", "rigor", "\n".join(lines), "# Evaluation"
    )
    ab = [
        "Ablation (grouped CV): AUC drop when the family is removed, and AUC with the family alone.",
        "",
        md_table(
            ["family", "AUC drop when removed", "AUC alone"],
            [[k, v["drop"], v["auc_alone"]] for k, v in r["ablation"].items()],
        ),
    ]
    update_section(docs_dir / "FEATURE_HYPOTHESES.md", "ablation", "\n".join(ab))
    fig_dir = docs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(list(r["ablation"]), [v["drop"] for v in r["ablation"].values()])
    ax.set_ylabel("AUC drop when removed")
    ax.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation.png", dpi=110)
    plt.close(fig)
