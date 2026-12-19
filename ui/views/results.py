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
    "logistic": "Logistic regression",
    "tree": "Decision tree",
    "rf": "Random forest",
    "gb": "Gradient boosting",
    "mlp": "MLP (32-16)",
    "cnn": "Frame CNN (ours)",
    "fusion": "Fusion",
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
    branch = _load("heldout_A.json")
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
    tab_a, tab_b, tab_c, tab_d = st.tabs(
        ["Held-out sources", "Source rotation", "Full table", "Reading the numbers"]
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
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button(
            "Download table (CSV)", df.to_csv(index=False), "model_comparison.csv"
        )
    with tab_d:
        st.markdown(
            "- **Held-out AUC**: trained on 232 videos, scored on 80 from sources never seen.\n"
            "- **Rotation**: four folds, each leaving out a whole real source. A high mean with a "
            "high spread means the model depends on which source it is shown.\n"
            "- A model that scores well in the rotation but near 0.5 on held-out sources has "
            "learned source habits, not what AI video looks like."
        )
