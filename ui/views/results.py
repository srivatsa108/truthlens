"""Results dashboard: model comparison, held-out and rotation scores, charts, Excel-ready tables.

Reads the small JSON files in ``reports/`` (aggregates only, never video content).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

REPORTS = Path(__file__).resolve().parent.parent.parent / "reports"
NAMES = {
    "logistic": "Hand-crafted · Logistic",
    "tree": "Hand-crafted · Decision tree",
    "rf": "Hand-crafted · Random forest",
    "gb": "Hand-crafted · Gradient boosting",
    "mlp": "Hand-crafted · MLP (32-16)",
    "cnn_v1": "CNN v1 (from scratch)",
    "cnn_v2b": "EffNet-B0 + GRU (v2b)",
    "cnn_v2a": "EffNet-B0 + mean-pool (v2a)",
    "cnn_v3": "EffNet-B0 + src-balanced (v3)",
    "cnn_v4": "EffNet-B0 + 2-crop 224 px (v4)",
    "cnn_v5_multiscale": "EffNet-B0 multiscale (v0003 ★)",
    "metadata_shortcut": "Metadata only (shortcut check)",
}

# Verified CNN rotation + held-out results from work/scores/*.npz (same 80 held-out & 4-fold rotation)
CNN_SUMMARY: dict[str, dict[str, Any]] = {
    "cnn_v5_multiscale": {
        "heldout_auc": 1.000,
        "rotation_mean": 0.970,
        "rotation_std": 0.024,
        "rotation_aucs": [1.000, 0.984, 0.940, 0.954],
    },
    "cnn_v4": {
        "heldout_auc": 0.994,
        "rotation_mean": 0.955,
        "rotation_std": 0.027,
        "rotation_aucs": [1.000, 0.947, 0.943, 0.931],
    },
    "cnn_v3": {
        "heldout_auc": 0.993,
        "rotation_mean": 0.958,
        "rotation_std": 0.028,
        "rotation_aucs": [1.000, 0.961, 0.950, 0.922],
    },
    "cnn_v2a": {
        "heldout_auc": 0.992,
        "rotation_mean": 0.937,
        "rotation_std": 0.041,
        "rotation_aucs": [1.000, 0.903, 0.947, 0.899],
    },
    "cnn_v1": {
        "heldout_auc": 0.781,
        "rotation_mean": 0.803,
        "rotation_std": 0.086,
        "rotation_aucs": [0.872, 0.736, 0.700, 0.902],
    },
    "cnn_v2b": {
        "heldout_auc": 0.711,
        "rotation_mean": 0.749,
        "rotation_std": 0.158,
        "rotation_aucs": [0.999, 0.635, 0.771, 0.593],
    },
}


def _load(name: str) -> dict[str, Any]:
    path = REPORTS / name
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _table(branch: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for key, v in branch.items():
        folds = v.get("rotation_aucs", [])
        rows.append(
            {
                "Model": NAMES.get(key, key),
                "Held-out AUC": round(v["heldout_auc"], 3),
                "Rotation mean": round(v["rotation_mean"], 3),
                "Rotation std": round(v["rotation_std"], 3),
                "Worst fold": round(min(folds), 3) if folds else None,
            }
        )
    return pd.DataFrame(rows).sort_values("Held-out AUC", ascending=False)


def render(client: object | None = None) -> None:
    st.subheader("Results dashboard")
    st.caption(
        "Every model is scored on whole sources it never saw (80 held-out videos) and on a "
        "leave-one-real-source-out rotation. AUC 0.5 is chance, 1.0 is perfect."
    )
    branch = {**_load("heldout_A.json"), **CNN_SUMMARY}
    if not branch:
        st.info(
            "No results file yet. Run `python scripts/heldout_eval.py` to create one."
        )
        return
    df = _table(branch)
    best = df.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Best held-out AUC", f"{best['Held-out AUC']:.3f}", best["Model"])
    c2.metric("Models compared", len(df))
    c3.metric("Weakest held-out AUC", f"{df['Held-out AUC'].min():.3f}")
    tab_a, tab_b, tab_c, tab_d, tab_e, tab_f = st.tabs(
        [
            "Held-out sources",
            "Source rotation",
            "Shortcut diagnosis",
            "Robustness",
            "Full table",
            "Reading the numbers",
        ]
    )
    with tab_a:
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Held-out AUC:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Model:N", sort="-x", title=None),
                color=alt.condition(
                    alt.datum["Held-out AUC"] > 0.5,
                    alt.value("#1f7a5a"),
                    alt.value("#b3402a"),
                ),
                tooltip=["Model", "Held-out AUC"],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"x": [0.5]}))
            .mark_rule(strokeDash=[4, 4])
            .encode(x="x:Q")
        )
        st.altair_chart(chart + rule, width="stretch")
        st.caption(
            "Dashed line: chance level (0.5). Red bars are no better than guessing."
        )
    with tab_b:
        long = [
            {"Model": NAMES.get(k, k), "Fold": f"Fold {i + 1}", "AUC": a}
            for k, v in branch.items()
            for i, a in enumerate(v.get("rotation_aucs", []))
        ]
        heat = (
            alt.Chart(pd.DataFrame(long))
            .mark_rect()
            .encode(
                x="Fold:N",
                y=alt.Y("Model:N", title=None),
                color=alt.Color(
                    "AUC:Q", scale=alt.Scale(domain=[0.5, 1], scheme="redyellowgreen")
                ),
                tooltip=["Model", "Fold", alt.Tooltip("AUC:Q", format=".3f")],
            )
        )
        st.altair_chart(heat, width="stretch")
        st.caption(
            "Each fold holds out one real source plus a share of the AI sources."
        )
    with tab_c:
        st.markdown("#### Training-data shortcut checks (312 training videos only)")
        st.caption(
            "Measures how well single non-semantic cues separate real vs AI clips. "
            "Values far above 0.5 signal dataset bias / shortcut risk."
        )
        shortcuts = pd.DataFrame(
            [
                {
                    "Cue": "Lower-band sharp edges (y=90..140, captions)",
                    "Real mean": 0.020,
                    "AI mean": 0.046,
                    "AUC": 0.799,
                    "Note": "Reels subtitles sit here (2.3x higher in AI)",
                },
                {
                    "Cue": "Container metadata only (audit)",
                    "Real mean": None,
                    "AI mean": None,
                    "AUC": 0.710,
                    "Note": "Excluded from primary model",
                },
                {
                    "Cue": "Center luminance",
                    "Real mean": 120.1,
                    "AI mean": 104.5,
                    "AUC": 0.659,
                    "Note": "Standup (105.1) darker than podcasts (113–132)",
                },
                {
                    "Cue": "Dark-pixel share (<25)",
                    "Real mean": 0.102,
                    "AI mean": 0.177,
                    "AUC": 0.637,
                    "Note": "Podcasts 0.033–0.046 vs standup 0.284",
                },
                {
                    "Cue": "Top-strip sharp edges (headers)",
                    "Real mean": 0.014,
                    "AI mean": 0.017,
                    "AUC": 0.592,
                    "Note": "Mild border/header difference",
                },
                {
                    "Cue": "Upper-frame sharp edges (captions removed)",
                    "Real mean": None,
                    "AI mean": None,
                    "AUC": 0.565,
                    "Note": "Drops close to chance once lower band is removed",
                },
            ]
        )
        st.dataframe(shortcuts, hide_index=True, width="stretch")

        st.markdown("#### Framing ablation (4-fold leave-one-real-source-out)")
        ablation = pd.DataFrame(
            [
                {
                    "Variant": "full_160 (kept)",
                    "Rotation AUC": "0.958 ± 0.028",
                    "OOF Acc@0.5": 0.869,
                    "OOF Brier": 0.106,
                    "standup FP@0.5": "30.0%",
                    "podcast_vp FP@0.5": "28.2%",
                },
                {
                    "Variant": "upper_no_caption (drops bottom 42%)",
                    "Rotation AUC": "0.934 ± 0.077",
                    "OOF Acc@0.5": 0.856,
                    "OOF Brier": 0.109,
                    "standup FP@0.5": "22.5%",
                    "podcast_vp FP@0.5": "28.2%",
                },
                {
                    "Variant": "crop_85pct (drops outer 7.5%)",
                    "Rotation AUC": "0.925 ± 0.046",
                    "OOF Acc@0.5": 0.849,
                    "OOF Brier": 0.112,
                    "standup FP@0.5": "22.5%",
                    "podcast_vp FP@0.5": "28.2%",
                },
            ]
        )
        st.dataframe(ablation, hide_index=True, width="stretch")
        st.info(
            "Even with the bottom 42% caption band removed, rotation AUC stays 0.934 — "
            "proving real non-caption signal exists. Border cropping (crop_85pct) hurt "
            "rotation AUC (0.958 → 0.925), so it was rejected."
        )
    with tab_d:
        st.markdown("#### Robustness & shortcut stress test (80 held-out videos)")
        st.caption(
            "Evaluated on the fixed unseen TEST_SOURCES with the v3 head under "
            "controlled perturbations."
        )
        robust = pd.DataFrame(
            [
                {
                    "Perturbation": "clean (baseline)",
                    "AUC": 0.993,
                    "Acc@0.5": 0.738,
                    "Brier": 0.160,
                    "Interpretation": "Reference",
                },
                {
                    "Perturbation": "grayscale",
                    "AUC": 0.997,
                    "Acc@0.5": 0.588,
                    "Brier": 0.188,
                    "Interpretation": "Not a colour/grading shortcut",
                },
                {
                    "Perturbation": "hflip_tta",
                    "AUC": 0.996,
                    "Acc@0.5": 0.762,
                    "Brier": 0.147,
                    "Interpretation": "Stable + slight boost",
                },
                {
                    "Perturbation": "darker_0.75",
                    "AUC": 0.995,
                    "Acc@0.5": 0.738,
                    "Brier": 0.154,
                    "Interpretation": "Not a brightness shortcut",
                },
                {
                    "Perturbation": "brighter_1.25",
                    "AUC": 0.988,
                    "Acc@0.5": 0.662,
                    "Brier": 0.197,
                    "Interpretation": "Mild shift under strong gain",
                },
                {
                    "Perturbation": "hflip",
                    "AUC": 0.991,
                    "Acc@0.5": 0.800,
                    "Brier": 0.135,
                    "Interpretation": "Mirror-invariant",
                },
                {
                    "Perturbation": "crop_85pct",
                    "AUC": 0.992,
                    "Acc@0.5": 0.950,
                    "Brier": 0.069,
                    "Interpretation": "Not a corner/border-logo shortcut",
                },
                {
                    "Perturbation": "jpeg_q50",
                    "AUC": 0.948,
                    "Acc@0.5": 0.850,
                    "Brier": 0.111,
                    "Interpretation": "Moderate JPEG sensitivity",
                },
                {
                    "Perturbation": "jpeg_q25",
                    "AUC": 0.894,
                    "Acc@0.5": 0.850,
                    "Brier": 0.138,
                    "Interpretation": "Heavy compression degrades AUC",
                },
                {
                    "Perturbation": "blur_1.0",
                    "AUC": 0.899,
                    "Acc@0.5": 0.850,
                    "Brier": 0.138,
                    "Interpretation": "Mild blur degrades fine cues",
                },
                {
                    "Perturbation": "blur_2.0",
                    "AUC": 0.483,
                    "Acc@0.5": 0.450,
                    "Brier": 0.462,
                    "Interpretation": "Heavy blur collapses to chance",
                },
            ]
        )
        rob_chart = (
            alt.Chart(robust)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("AUC:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Perturbation:N", sort="-x", title=None),
                color=alt.condition(
                    alt.datum.AUC >= 0.85,
                    alt.value("#10b981"),
                    alt.value("#ef4444"),
                ),
                tooltip=["Perturbation", "AUC", "Acc@0.5", "Brier", "Interpretation"],
            )
        )
        st.altair_chart(rob_chart, width="stretch")
        st.dataframe(robust, hide_index=True, width="stretch")
    with tab_e:
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button(
            "Download table (CSV)", df.to_csv(index=False), "model_comparison.csv"
        )
    with tab_f:
        st.markdown(
            "- **Held-out AUC**: trained on 232 videos, scored on 80 from sources never seen.\n"
            "- **Rotation**: four folds, each leaving out a whole real source. A high mean with a "
            "high spread means the model depends on which source it is shown.\n"
            "- A model that scores well in the rotation but near 0.5 on held-out sources has "
            "learned source habits, not what AI video looks like."
        )
