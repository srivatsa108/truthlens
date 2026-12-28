"""Presentation mode: the key numbers in script order, with a last-known-good fallback."""

from __future__ import annotations

import base64
from typing import Any

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.common import DISCLAIMER

STEPS = ["1. Result", "2. Models", "3. Features", "4. Failures", "5. Live demo"]


def _fetch(key: str, call: Any) -> tuple[Any, bool]:
    """Return (data, is_stale). A failed call falls back to the last good copy."""
    try:
        data = call()
        st.session_state[f"lkg_{key}"] = data
        return data, False
    except ApiError:
        return st.session_state.get(f"lkg_{key}"), True


def _curves(evaluation: dict[str, Any] | None) -> None:
    figs = (evaluation or {}).get("figures", {})
    names = [
        n for n in ("roc.png", "calibration.png", "verdict_confusion.png") if n in figs
    ]
    if not names:
        st.caption("Curves appear after the next training run.")
        return
    for col, name in zip(st.columns(len(names)), names, strict=True):
        col.image(base64.b64decode(figs[name]), width="stretch")
    st.caption(
        "ROC: how well AI is separated from real. Calibration: does 0.8 mean about 80% "
        "are AI. Verdicts: what the three labels got right or wrong. All out-of-fold."
    )


def _result(summary: dict[str, Any], evaluation: dict[str, Any] | None) -> None:
    m = summary["metrics"]
    lo, hi = m["nested_auc"]["ci95"]
    st.markdown(f"## ROC-AUC {m['nested_auc']['point']:.2f}")
    st.caption("Every score comes from videos the model never saw in training.")
    a, b, c, d = st.columns(4)
    a.metric(
        "ROC-AUC",
        f"{m['nested_auc']['point']:.3f}",
        help="1.0 is perfect, 0.5 is a coin flip.",
    )
    b.metric(
        "95% interval", f"{lo:.2f} to {hi:.2f}", help="Bootstrap, resampled by group."
    )
    brier = m.get("oof_brier", m.get("brier"))
    c.metric(
        "Brier score",
        f"{brier:.3f}" if brier is not None else "n/a",
        help="Probability quality. Lower is better.",
    )
    share = m.get(
        "share_uncertain", summary.get("thresholds", {}).get("share_uncertain")
    )
    d.metric(
        "Share uncertain",
        f"{share:.0%}" if share is not None else "n/a",
        help="Videos we decline to call.",
    )
    st.info(
        "A wide interval means the dataset is small. We report it instead of hiding it."
    )
    _curves(evaluation)


def _models(summary: dict[str, Any]) -> None:
    comp = pd.DataFrame(summary["comparison"]).T[["auc_mean", "auc_std"]]
    chosen = summary["model_name"]
    st.markdown(f"## We chose **{chosen}**")
    st.bar_chart(comp["auc_mean"], horizontal=True)
    st.dataframe(comp.rename_axis("candidate"), width="stretch")
    st.caption(summary["selection_reason"])


def _features(evaluation: dict[str, Any] | None) -> None:
    st.markdown("## Which features matter")
    figs = (evaluation or {}).get("figures", {})
    if "ablation.png" in figs:
        st.image(base64.b64decode(figs["ablation.png"]), width=640)
        st.caption(
            "Removing a family of features and re-scoring shows what the model relies on."
        )
    else:
        st.info("Run the evaluate job to produce the ablation chart.")


def _failures(gallery: dict[str, Any] | None) -> None:
    st.markdown("## Where it fails")
    st.markdown((gallery or {}).get("markdown", "Not generated yet."))


def _demo() -> None:
    st.markdown("## Live demo")
    st.write("Open the **Detect** page and upload a clip.")
    st.warning("Use a synthetic or public clip on stage, never a private one.")


def render(client: ApiClient) -> None:
    st.header("Presentation mode")
    st.caption(DISCLAIMER)
    summary, stale1 = _fetch("summary", client.model_summary)
    evaluation, stale2 = _fetch("evaluation", lambda: client.report("evaluation"))
    gallery, stale3 = _fetch("gallery", lambda: client.report("failure_gallery"))
    if stale1 or stale2 or stale3:
        st.warning("The service is not answering. Showing the last known good numbers.")
    if not summary or not summary.get("available"):
        st.info("No trained model yet. Train one from the Train and validate page.")
        return
    step = st.segmented_control("Section", STEPS, default=STEPS[0], key="present_step")
    st.divider()
    if step == STEPS[1] and summary.get("comparison"):
        _models(summary)
    elif step == STEPS[1]:
        st.info("See the Results page: there is one model, TraceNet.")
    elif step == STEPS[2]:
        _features(evaluation)
    elif step == STEPS[3]:
        _failures(gallery)
    elif step == STEPS[4]:
        _demo()
    else:
        _result(summary, evaluation)
