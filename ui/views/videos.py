"""Video results: the label and the honest score of every labelled video."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError

OUTCOME_TEXT = {
    "correct": "Correct",
    "wrong": "Wrong",
    "uncertain": "Uncertain (no confident verdict)",
}


def render(client: ApiClient) -> None:
    st.header("Video results")
    try:
        data = client.video_results()
    except ApiError as exc:
        st.warning(str(exc))
        return
    df = pd.DataFrame(data["rows"])
    low, high = data["thresholds"]
    st.caption(
        "Every labelled video with the model's score for it. Each score comes from a model "
        "that never saw that video's source (leave-one-real-source-out), so this is an "
        "honest view and not memorised. Verdict: below "
        f"{low:.2f} likely real, above {high:.2f} likely AI, otherwise uncertain."
    )
    ver, cur = data.get("model_version"), data.get("current_version")
    if ver and cur and ver != cur:
        st.warning(f"These scores are from model {ver}, but the live model is {cur}.")
    elif ver:
        st.caption(f"Scores from the live model {ver}.")
    n = len(df)
    counts = df["outcome"].value_counts()
    a, b, c, d = st.columns(4)
    a.metric("Videos", n)
    b.metric(
        "Correct", f"{counts.get('correct', 0)} ({counts.get('correct', 0) / n:.0%})"
    )
    c.metric("Wrong", f"{counts.get('wrong', 0)} ({counts.get('wrong', 0) / n:.0%})")
    d.metric(
        "Uncertain",
        f"{counts.get('uncertain', 0)} ({counts.get('uncertain', 0) / n:.0%})",
    )

    try:
        st.download_button(
            "Download everything (Excel)",
            client.video_results_xlsx(),
            "truthlens_results.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            help="Sheets: Summary, Model comparison, All videos, By source.",
        )
    except ApiError as exc:
        st.warning(str(exc))

    f1, f2, f3 = st.columns(3)
    label = f1.selectbox("Label", ["All", "Real", "AI"])
    outcome = f2.selectbox("Outcome", ["All", *OUTCOME_TEXT])
    sources = f3.multiselect("Source", sorted(df["source"].unique()))
    view = df
    if label != "All":
        view = view[view["label"] == label]
    if outcome != "All":
        view = view[view["outcome"] == outcome]
    if sources:
        view = view[view["source"].isin(sources)]
    view = view.sort_values(
        ["outcome", "p_fake"],
        key=lambda s: (
            s.map({"wrong": 0, "uncertain": 1, "correct": 2})
            if s.name == "outcome"
            else s
        ),
    )
    st.dataframe(
        view.rename(
            columns={
                "filename": "File",
                "label": "True label",
                "source": "Source",
                "p_fake": "AI score",
                "verdict": "Model verdict",
                "outcome": "Outcome",
            }
        ),
        column_config={
            "AI score": st.column_config.ProgressColumn(
                "AI score", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Download this table (CSV)",
        view.to_csv(index=False),
        "video_results.csv",
        "text/csv",
    )

    st.subheader("By source")
    st.caption(
        "Sources are whole recordings or accounts. A weak source shows where the model struggles."
    )
    per = (
        df.groupby(["label", "source"])
        .agg(
            videos=("p_fake", "size"),
            mean_ai_score=("p_fake", "mean"),
            correct=("outcome", lambda s: (s == "correct").mean()),
        )
        .reset_index()
        .rename(
            columns={
                "label": "True label",
                "source": "Source",
                "videos": "Videos",
                "mean_ai_score": "Mean AI score",
                "correct": "Share correct",
            }
        )
    )
    st.dataframe(
        per.round(2).sort_values("Share correct"),
        column_config={
            "Share correct": st.column_config.ProgressColumn(
                "Share correct", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
        hide_index=True,
        width="stretch",
    )
