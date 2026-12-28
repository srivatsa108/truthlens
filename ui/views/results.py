"""Results: confusion matrices and scores of TraceNet, from reports/tracenet.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPORT = Path(__file__).resolve().parents[2] / "reports" / "tracenet.json"
TITLES = {
    "validation": "Validation (held back from training)",
    "new_videos": "New videos, generators seen in training",
    "unseen_generators": "Generators never seen in training",
    "newest_generators": "The newest generators",
    "other_collection": "A different video collection",
    "supplied": "Your own videos",
}


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


# (report key, label, meaning). "AI" is the positive class throughout.
GROUPS = [
    (
        "Mistakes at the 50% cut-off",
        [
            ("accuracy", "Accuracy", "Share of all videos called correctly. Misleading when one class dominates. Higher is better."),
            ("precision", "Precision", "When it says AI, how often that is true. Higher is better."),
            ("recall", "Recall", "Share of AI videos it catches. Higher is better."),
            ("specificity", "Specificity", "Share of real videos it correctly leaves alone. Higher is better."),
            ("false_positive_rate", "False positive rate", "Share of real videos wrongly called AI. The harmful mistake. Lower is better."),
            ("false_negative_rate", "False negative rate", "Share of AI videos that slip through. Lower is better."),
            ("f1", "F1", "One number balancing precision and recall. Higher is better."),
            ("balanced_accuracy", "Balanced accuracy", "Average of recall and specificity, so uneven class sizes do not flatter it. Higher is better."),
            ("mcc", "MCC", "Agreement using all four outcomes. 1 is perfect, 0 is guessing, below 0 is worse than guessing."),
        ],
    ),
    (
        "Ranking, whatever the cut-off",
        [
            ("auc", "ROC-AUC", "Chance that a random AI video scores above a random real one. 50% is a coin toss. Higher is better."),
            ("pr_auc", "PR-AUC", "How well precision holds up while catching more AI videos. Guessing scores the share of AI videos in the set. Higher is better."),
            ("eer", "Equal error rate", "Error rate at the cut-off where both kinds of mistake are equally common. Lower is better."),
        ],
    ),
    (
        "Can the percentage be trusted?",
        [
            ("brier", "Brier score", "Average squared gap between score and truth. Always answering 50% gets 0.25. Lower is better."),
            ("log_loss", "Log loss", "Like Brier, but punishes confident wrong answers harder. Always answering 50% gets 0.69. Lower is better."),
        ],
    ),
    (
        "The uncertain zone",
        [
            ("decided_share", "Decided share", "How often it commits to real or AI. Higher is better."),
            ("decided_accuracy", "Decided accuracy", "How often it is right when it commits. Higher is better."),
        ],
    ),
]  # fmt: skip
PLAIN_NUMBERS = {"mcc", "brier", "log_loss"}  # not percentages


def _value(key: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if key in PLAIN_NUMBERS else _percent(value)


def _section(result: dict[str, Any], picture: Path) -> None:
    for title, group in GROUPS:
        st.markdown(f"**{title}**")
        for start in range(0, len(group), 5):
            cols = st.columns(5)
            for col, (key, label, meaning) in zip(
                cols, group[start : start + 5], strict=False
            ):
                col.metric(label, _value(key, result.get(key)), help=meaning)
    st.markdown("#### Confusion matrix")
    if picture.exists():
        st.image(str(picture), width="stretch")
    truth = ["truly real", "truly AI"]
    left, right = st.columns(2)
    left.markdown("**Confusion matrix** (cut-off 50%)")
    left.table(
        pd.DataFrame(
            result["confusion"], index=truth, columns=["called real", "called AI"]
        )
    )
    right.markdown("**With the uncertain zone**")
    right.table(
        pd.DataFrame(
            result["verdicts"], index=truth, columns=["real", "uncertain", "AI"]
        )
    )
    st.markdown("**By source**")
    rows = [
        {"source": name, "videos": v["n"], "called correctly": _percent(v["correct"])}
        for name, v in result["sources"].items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if result.get("note"):
        st.caption(result["note"].capitalize() + ".")


def render(client: object | None = None) -> None:
    st.subheader("How well TraceNet does")
    if not REPORT.exists():
        st.info("No results yet. Run scripts/train_cnn_rnn.py to train the model.")
        return
    data: dict[str, Any] = json.loads(REPORT.read_text(encoding="utf-8"))
    st.caption(
        f"Trained from random weights on {data['train_videos']} videos. "
        "Precision and recall are for the AI class."
    )
    with st.expander("What each measurement tells you"):
        for title, group in GROUPS:
            st.markdown(f"**{title}**")
            st.markdown("\n".join(f"- **{label}:** {text}" for _, label, text in group))
    results = data["results"]
    for tab, name in zip(
        st.tabs([TITLES.get(n, n) for n in results]), results, strict=True
    ):
        with tab:
            _section(results[name], REPORT.with_name(f"tracenet_confusion_{name}.png"))
