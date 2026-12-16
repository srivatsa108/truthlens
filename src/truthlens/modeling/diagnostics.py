"""Faithfulness deletion test and the failure gallery, from out-of-fold models."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from truthlens.config import AppConfig
from truthlens.docs_util import md_table, update_section
from truthlens.explain.evidence_text import evidence_sentence, phrase
from truthlens.explain.shap_explainer import ShapExplainer
from truthlens.modeling import trainer as T
from truthlens.modeling.calibration import Calibrator
from truthlens.modeling.cv import grouped_splits
from truthlens.modeling.store import ModelRegistry
from truthlens.modeling.training import load_training_table, matrix

K_DELETE = 3
N_RANDOM = 10


def _confidence(p: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.maximum(p, 1 - p))


def run_diagnostics(
    cfg: AppConfig,
    work_dir: Path,
    docs_dir: Path,
    registry: ModelRegistry,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    df = load_training_table(work_dir, cfg)
    x, y, g, cols = matrix(df, cfg)
    keys = df["key"].tolist()
    manifest = registry.current_manifest()
    name, params = manifest["model_name"], manifest["params"]
    cal = Calibrator.from_dict(manifest["calibrator"])
    low, high = manifest["thresholds"]["low"], manifest["thresholds"]["high"]
    n_splits = max(
        2, min(cfg.cv.n_splits, len(set(g.tolist())), int(np.bincount(y).min()))
    )
    folds = grouped_splits(y, g, n_splits, 1, cfg.cv.seed)[0]
    rng = np.random.default_rng(cfg.cv.seed)

    top_drop: list[float] = []
    rand_drop: list[float] = []
    p_cal_all = np.full(len(y), np.nan)
    ev: dict[int, list[str]] = {}
    for f, (tr, te) in enumerate(folds):
        if progress:
            progress(f / len(folds), f"fold {f + 1}/{len(folds)}")
        model = T.make_model(name, params, cfg.cv.seed, cfg.model.n_estimators)
        model.fit(x[tr], y[tr])
        ex = ShapExplainer(model, x[tr])
        contrib = ex.contributions(x[te])
        p0 = model.predict_proba(x[te])[:, 1]
        med = np.median(x[tr], axis=0)
        k = min(K_DELETE, x.shape[1])
        xt = x[te].copy()
        for i in range(len(te)):
            idx = np.argsort(-np.abs(contrib[i]))[:k]
            xt[i, idx] = med[idx]
        top_drop += (
            _confidence(p0) - _confidence(model.predict_proba(xt)[:, 1])
        ).tolist()
        per_item = np.zeros(len(te))
        for _ in range(N_RANDOM):
            xr = x[te].copy()
            for i in range(len(te)):
                idx = rng.choice(x.shape[1], size=k, replace=False)
                xr[i, idx] = med[idx]
            per_item += _confidence(p0) - _confidence(model.predict_proba(xr)[:, 1])
        rand_drop += (per_item / N_RANDOM).tolist()
        p_cal_all[te] = cal.transform(ex.to_probability(ex.raw_output(x[te])))
        for j, i in enumerate(te):
            order = np.argsort(-np.abs(contrib[j]))[:3]
            ev[int(i)] = [
                evidence_sentence(
                    cols[int(c)],
                    float(x[i, c]),
                    float((x[tr][y[tr] == 0, c] <= x[i, c]).mean() * 100),
                    float((x[tr][y[tr] == 1, c] <= x[i, c]).mean() * 100),
                    "AI" if contrib[j, c] > 0 else "real",
                )
                for c in order
            ]

    td, rd = np.array(top_drop), np.array(rand_drop)
    faith = {
        "k": K_DELETE,
        "mean_conf_drop_top_shap": float(td.mean()),
        "mean_conf_drop_random": float(rd.mean()),
        "share_top_greater": float((td > rd).mean()),
        "n": int(len(td)),
        "faithful": bool(td.mean() > rd.mean()),
    }

    def pick(
        mask: NDArray[np.bool_], score: NDArray[np.float64], n: int = 2
    ) -> list[int]:
        idx = np.where(mask)[0]
        return [int(i) for i in idx[np.argsort(-score[idx])][:n]]

    conf_ai = np.abs(p_cal_all - 0.5)
    cats = {
        "True positive (AI caught)": pick((y == 1) & (p_cal_all > high), conf_ai),
        "True negative (real passed)": pick((y == 0) & (p_cal_all < low), conf_ai),
        "False positive (real flagged as AI)": pick(
            (y == 0) & (p_cal_all > high), conf_ai
        ),
        "False negative (AI missed)": pick((y == 1) & (p_cal_all < low), conf_ai),
        "Uncertain": pick((p_cal_all >= low) & (p_cal_all <= high), -conf_ai),
    }
    gallery: list[dict[str, Any]] = []
    for cat, idxs in cats.items():
        if not idxs:
            gallery.append(
                {
                    "category": cat,
                    "id": "-",
                    "p_fake": float("nan"),
                    "truth": "-",
                    "evidence": [],
                    "reason": "None in the out-of-fold predictions.",
                }
            )
        for i in idxs:
            predicted = "AI" if p_cal_all[i] > 0.5 else "real"
            truth = "AI" if y[i] == 1 else "real"
            reason = (
                f"The model leaned {predicted} on '{phrase(_top_feature(ev[i], cols))[0]}'"
                f" while the truth is {truth}."
                if predicted != truth
                else f"Evidence agreed with the truth ({truth})."
            )
            gallery.append(
                {
                    "category": cat,
                    "id": hashlib.sha256(keys[i].encode()).hexdigest()[:8],
                    "p_fake": float(p_cal_all[i]),
                    "truth": truth,
                    "evidence": ev[i],
                    "reason": reason,
                }
            )
    result = {"faithfulness": faith, "gallery": gallery}
    (work_dir / "gallery.json").write_text(json.dumps(result))
    write_diagnostic_docs(result, docs_dir)
    if progress:
        progress(1.0, "done")
    return result


def _top_feature(sentences: list[str], cols: list[str]) -> str:
    """Recover the feature name behind the first evidence sentence."""
    first = sentences[0].lower() if sentences else ""
    for c in cols:
        if phrase(c)[0].lower() in first:
            return c
    return cols[0]


def write_diagnostic_docs(r: dict[str, Any], docs_dir: Path) -> None:
    f = r["faithfulness"]
    body = [
        "## 5. Faithfulness of the explanations (deletion test)",
        "",
        f"On out-of-fold videos ({f['n']}), the top {f['k']} SHAP features of each video were "
        "replaced with training medians and the model's confidence in its own prediction was "
        "re-measured. Random features of the same count were the control.",
        "",
        md_table(
            ["intervention", "mean drop in confidence"],
            [
                [
                    f"neutralise top {f['k']} SHAP features",
                    f["mean_conf_drop_top_shap"],
                ],
                [f"neutralise {f['k']} random features", f["mean_conf_drop_random"]],
            ],
        ),
        "",
        f"Top-SHAP deletion hurt more than random deletion for {f['share_top_greater']:.0%} of videos. "
        + (
            "The explanations are faithful to the model."
            if f["faithful"]
            else "The explanations are NOT clearly more faithful than chance; say so."
        ),
    ]
    update_section(
        docs_dir / "EVALUATION.md", "faithfulness", "\n".join(body), "# Evaluation"
    )
    lines = [
        "Out-of-fold examples. Ids are one-way hashes; no frames, names or videos are shown. "
        "For slides use synthetic stand-ins, never private frames.",
        "",
        md_table(
            ["category", "id", "p(AI)", "truth", "why (honest one-liner)"],
            [
                [e["category"], e["id"], e["p_fake"], e["truth"], e["reason"]]
                for e in r["gallery"]
            ],
        ),
        "",
    ]
    for e in r["gallery"]:
        lines.append(f"**{e['category']} `{e['id']}`**")
        lines += [f"- {s}" for s in e["evidence"]]
        lines.append("")
    update_section(
        docs_dir / "FAILURE_GALLERY.md",
        "gallery",
        "\n".join(lines),
        "# Failure gallery",
    )


def write_model_card(
    registry: ModelRegistry, docs_dir: Path, rigor: dict[str, Any] | None
) -> None:
    cur = registry.current()
    if not cur:
        return
    m = registry.manifest(cur)
    mt = m["metrics"]
    lines = [
        f"## Model {cur}: {m['model_name']}",
        "",
        f"- **Task:** probability that a short video is AI-generated (1 = AI). Created {m['created']}.",
        f"- **Data:** {m['n_videos']} supplied training videos in {m['n_groups']} inferred source groups. "
        "No external data or pretrained models. Data file hash: "
        + m["data_files_sha256"][:16]
        + "...",
        f"- **Features:** {len(m['features'])} content features (families: "
        f"{sorted({c.split('.')[0] for c in m['features']})}). Metadata is excluded from the primary model.",
        f"- **Validation:** nested grouped CV. ROC-AUC {mt['nested_auc']['point']:.3f} "
        f"(95% CI {mt['nested_auc']['ci95'][0]:.3f} to {mt['nested_auc']['ci95'][1]:.3f}); "
        f"PR-AUC {mt['nested_pr_auc']['point']:.3f}; Brier {mt['brier']:.3f}.",
        f"- **Verdict bands:** likely real below {m['thresholds']['low']:.2f}, likely AI above "
        f"{m['thresholds']['high']:.2f}; {mt['share_uncertain']:.0%} of videos land in uncertain.",
    ]
    if rigor:
        lines.append(
            f"- **Permutation test:** p = {rigor['permutation']['p_value']:.3f} "
            f"({rigor['permutation']['n']} shuffles)."
        )
    lines += [
        "- **Intended use:** triage and explanation of short social-media style clips; a human decides.",
        "- **Out of scope:** legal or disciplinary proof, long videos, audio, generators absent from training.",
        "- **Known limits:** small data, possible source bias, new generators, compression and re-upload "
        "change the signal, probabilities are estimates. See EVALUATION.md for robustness numbers.",
        "- **Integrity:** artifacts are SHA-256 verified on load; format is skops, not raw pickle.",
    ]
    update_section(docs_dir / "MODEL_CARD.md", "card", "\n".join(lines), "# Model card")
