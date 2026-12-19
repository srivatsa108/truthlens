"""Results dashboard: dynamically reads reports/heldout_A.json, exp_*.json & stress_*.json."""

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
    "v0003_ref": "v0003 (EffNet 160+2crop224)",
    "v0003_effnet": "v0003 (EffNet 160+2crop224)",
    "cnn_v1": "CNN v1 (from scratch)",
    "cnn_v2b": "EffNet-B0 + GRU (v2b)",
    "cnn_v2a": "EffNet-B0 + mean-pool (v2a)",
    "cnn_v3": "EffNet-B0 + src-balanced (v3)",
    "cnn_v4": "EffNet-B0 + 2-crop 224 px (v4)",
    "cnn_v5_multiscale": "EffNet-B0 multiscale (v0003)",
}

# Verified historical CNN baselines from work/scores/*.npz
CNN_HISTORY: dict[str, dict[str, Any]] = {
    "cnn_v4": {
        "heldout_auc": 0.994,
        "heldout_acc": 0.938,
        "rotation_mean": 0.955,
        "rotation_std": 0.027,
        "rotation_aucs": [1.000, 0.947, 0.943, 0.931],
        "oof_brier": 0.096,
        "notes": "2-crop 224 px EfficientNet-B0",
    },
    "cnn_v3": {
        "heldout_auc": 0.993,
        "heldout_acc": 0.738,
        "rotation_mean": 0.958,
        "rotation_std": 0.028,
        "rotation_aucs": [1.000, 0.961, 0.950, 0.922],
        "oof_brier": 0.106,
        "notes": "L2 + source-balanced + Platt (v0001)",
    },
    "cnn_v2a": {
        "heldout_auc": 0.992,
        "heldout_acc": 0.512,
        "rotation_mean": 0.937,
        "rotation_std": 0.041,
        "rotation_aucs": [1.000, 0.903, 0.947, 0.899],
        "oof_brier": None,
        "notes": "Mean-pool + Logistic C=0.01 (uncalibrated)",
    },
    "cnn_v1": {
        "heldout_auc": 0.781,
        "heldout_acc": 0.512,
        "rotation_mean": 0.803,
        "rotation_std": 0.086,
        "rotation_aucs": [0.872, 0.736, 0.700, 0.902],
        "oof_brier": None,
        "notes": "From-scratch FrameCNN (overfits)",
    },
    "cnn_v2b": {
        "heldout_auc": 0.711,
        "heldout_acc": 0.600,
        "rotation_mean": 0.749,
        "rotation_std": 0.158,
        "rotation_aucs": [0.999, 0.635, 0.771, 0.593],
        "oof_brier": None,
        "notes": "EffNet-B0 + GRU head (overfits)",
    },
}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _load_all_experiments() -> dict[str, dict[str, Any]]:
    combined: dict[str, dict[str, Any]] = {}
    for k, v in _load_json(REPORTS / "heldout_A.json").items():
        combined[k] = {**v, "source_file": "heldout_A.json"}
    for k, v in CNN_HISTORY.items():
        combined[k] = {**v, "source_file": "history"}
    for path in sorted(REPORTS.glob("exp_*.json")):
        data = _load_json(path)
        prefix = path.stem.removeprefix("exp_")
        for k, v in data.items():
            if (
                not isinstance(v, dict)
                or "heldout_auc" not in v
                or v.get("verdict") == "UNAVAILABLE"
            ):
                continue
            label = f"{k} ({prefix})" if k in combined else k
            combined[label] = {**v, "source_file": path.name}
    return combined


def _load_stress_reports() -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(REPORTS.glob("stress_*.json")):
        data = _load_json(path)
        if "perturbations" in data:
            out.append((path.stem, data))
    return out


def _table(branch: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for key, v in branch.items():
        folds = v.get("rotation_aucs", [])
        rows.append(
            {
                "Model": NAMES.get(key, key),
                "Held-out AUC": round(float(v["heldout_auc"]), 3),
                "Held-out Acc": (
                    round(float(v["heldout_acc"]), 3)
                    if v.get("heldout_acc") is not None
                    else None
                ),
                "Rotation mean": round(float(v["rotation_mean"]), 3),
                "Rotation std": round(float(v["rotation_std"]), 3),
                "Worst fold": round(min(folds), 3) if folds else None,
                "OOF Brier": (
                    round(float(v["oof_brier"]), 3)
                    if v.get("oof_brier") is not None
                    else None
                ),
                "Verdict": v.get("verdict", ""),
                "Source": v.get("source_file", ""),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["Rotation mean", "Held-out AUC"], ascending=False
    )


def _zone() -> tuple[float, float]:
    """The shipped model's own thresholds (low, high), read from its manifest."""
    try:
        m = json.loads(
            (REPORTS.parent / "models" / "current" / "manifest.json").read_text()
        )
        return float(m["thresholds"]["low"]), float(m["thresholds"]["high"])
    except (OSError, KeyError, ValueError):
        return 0.35, 0.65


def _verdict(p: float) -> str:
    """Same rule as the model: below low is real, above high is AI, else uncertain."""
    low, high = _zone()
    if p < low:
        return "Real"
    return "AI generated" if p > high else "Uncertain"


def _test_predictions() -> None:
    """Show the scored test clips with a verdict, and offer downloads."""
    root = REPORTS.parent
    xlsx, csv_path = root / "testdata_predictions.xlsx", root / "predictions.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df["verdict"] = df["p_fake"].astype(float).map(_verdict)
    st.subheader("Test clip results")
    st.caption(
        "The 40 unlabelled test clips, scored once with the final model. "
        "AI generated at 0.65 or above, real at 0.35 or below, uncertain in between. "
        "The true labels are not known, so this is not an accuracy."
    )
    counts = df["verdict"].value_counts()
    a, b, c, d = st.columns(4)
    a.metric("Clips scored", len(df))
    b.metric("AI generated", int(counts.get("AI generated", 0)))
    c.metric("Uncertain", int(counts.get("Uncertain", 0)))
    d.metric("Real", int(counts.get("Real", 0)))
    st.bar_chart(df.sort_values("p_fake").set_index("filename")["p_fake"], height=260)
    st.dataframe(
        df.sort_values("p_fake", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "filename": "Clip",
            "p_fake": st.column_config.ProgressColumn(
                "Chance AI", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "verdict": "Verdict",
        },
    )
    left, mid, right = st.columns(3)
    left.download_button(
        "Download with verdict (.csv)",
        df.to_csv(index=False).encode(),
        "predictions_with_verdict.csv",
        "text/csv",
    )
    if xlsx.exists():
        mid.download_button(
            "Download Excel (.xlsx)",
            xlsx.read_bytes(),
            "testdata_predictions.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    right.download_button(
        "Submission file (predictions.csv)",
        csv_path.read_bytes(),
        "predictions.csv",
        "text/csv",
    )
    st.caption(
        "predictions.csv is the exact file the brief asks for (filename, p_fake only). "
        "The verdict version is for reading."
    )


def render(client: object | None = None) -> None:
    st.subheader("Results dashboard")
    st.caption(
        "Automatically loads reports/heldout_A.json, reports/exp_*.json, and "
        "reports/stress_*.json. Every model uses the same 80 held-out videos and "
        "4-fold leave-one-real-source-out rotation."
    )
    branch = _load_all_experiments()
    if not branch:
        st.info("No results files found in reports/.")
        return
    df = _table(branch)
    best = df.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Best rotation AUC", f"{best['Rotation mean']:.3f}", str(best["Model"]))
    c2.metric("Experiments compared", len(df))
    c3.metric("Best held-out AUC", f"{df['Held-out AUC'].max():.3f}")
    _test_predictions()

    tab_a, tab_b, tab_c, tab_d, tab_e, tab_f = st.tabs(
        [
            "Held-out sources",
            "Source rotation",
            "Stress test",
            "Shortcut diagnosis",
            "Full table",
            "Reading the numbers",
        ]
    )
    with tab_a:
        plot_df = df.copy()
        plot_df["Band"] = plot_df["Held-out AUC"].apply(
            lambda v: (
                ">= 0.90" if v >= 0.90 else ("0.60–0.90" if v > 0.60 else "<= 0.60")
            )
        )
        chart = (
            alt.Chart(plot_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Held-out AUC:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Model:N", sort="-x", title=None),
                color=alt.Color(
                    "Band:N",
                    scale=alt.Scale(
                        domain=[">= 0.90", "0.60–0.90", "<= 0.60"],
                        range=["#10b981", "#f59e0b", "#ef4444"],
                    ),
                    legend=alt.Legend(title="Held-out AUC"),
                ),
                tooltip=["Model", "Held-out AUC", "Held-out Acc", "Rotation mean"],
            )
            .properties(height=max(320, 24 * len(plot_df)))
        )
        rule = (
            alt.Chart(pd.DataFrame({"x": [0.5]}))
            .mark_rule(strokeDash=[4, 4])
            .encode(x="x:Q")
        )
        st.altair_chart(chart + rule, width="stretch")
        st.caption(
            "Dashed line: chance level (0.5). Green >= 0.90, amber 0.60–0.90, red <= 0.60."
        )

    with tab_b:
        long = [
            {"Model": NAMES.get(k, k), "Fold": f"Fold {i + 1}", "AUC": float(a)}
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
            .properties(height=max(320, 22 * len(branch)))
        )
        st.altair_chart(heat, width="stretch")
        st.caption(
            "Each fold holds out one whole real source plus a balanced share of AI accounts."
        )

    with tab_c:
        stress_list = _load_stress_reports()
        if not stress_list:
            st.info("No reports/stress_*.json files found yet.")
        for stem, data in stress_list:
            st.markdown(f"#### {stem} — {data.get('model', '')}")
            perts = pd.DataFrame(
                [{"Perturbation": k, **v} for k, v in data["perturbations"].items()]
            )
            if "delta_auc" in perts.columns:
                dchart = (
                    alt.Chart(perts)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("delta_auc:Q", title="AUC change vs clean"),
                        y=alt.Y("Perturbation:N", sort="x", title=None),
                        color=alt.condition(
                            alt.datum.delta_auc >= -0.02,
                            alt.value("#10b981"),
                            alt.value("#ef4444"),
                        ),
                        tooltip=[
                            "Perturbation",
                            "auc",
                            "delta_auc",
                            "acc",
                            "delta_acc",
                            "verdict_flip_pct",
                        ],
                    )
                )
                st.altair_chart(dchart, width="stretch")
            st.dataframe(perts, hide_index=True, width="stretch")

    with tab_d:
        st.markdown("#### Training-data shortcut checks (312 training videos only)")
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
                    "Note": "Near chance once lower band is removed",
                },
            ]
        )
        st.dataframe(shortcuts, hide_index=True, width="stretch")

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
            "- **Stress test (`ΔAUC`)**: format-only changes (low bitrate, 360p, grayscale, flip) "
            "should barely move AUC; large drops reveal format shortcuts.\n"
            "- **Rule 6**: a new model is promoted only if it beats the current shipped model on "
            "both rotation AUC mean and held-out accuracy without a worse per-fold minimum."
        )
