"""Presentation mode: the key numbers in script order, with a last-known-good fallback."""

from __future__ import annotations

import base64
from typing import Any

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.common import DISCLAIMER


def _fetch(key: str, call: Any) -> tuple[Any, bool]:
    """Return (data, is_stale). A failed call falls back to the last good copy."""
    try:
        data = call()
        st.session_state[f"lkg_{key}"] = data
        return data, False
    except ApiError:
        return st.session_state.get(f"lkg_{key}"), True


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
    st.subheader("1. The result, honestly")
    m = summary["metrics"]
    a, b, c = st.columns(3)
    a.metric(
        "Nested grouped-CV ROC-AUC",
        f"{m['nested_auc']['point']:.3f}",
        help="Out-of-fold, group-aware.",
    )
    b.metric(
        "95% interval",
        f"{m['nested_auc']['ci95'][0]:.2f} to {m['nested_auc']['ci95'][1]:.2f}",
    )
    c.metric("Share uncertain", f"{m['share_uncertain']:.0%}")
    st.subheader("2. Model comparison")
    comp = pd.DataFrame(summary["comparison"]).T[["auc_mean", "auc_std"]]
    st.bar_chart(comp["auc_mean"])
    st.dataframe(comp.rename_axis("candidate"), use_container_width=True)
    st.caption(summary["selection_reason"])
    st.subheader("3. Which features matter (ablation)")
    figs = (evaluation or {}).get("figures", {})
    if "ablation.png" in figs:
        st.image(base64.b64decode(figs["ablation.png"]), width=480)
    else:
        st.info("Run the evaluate job to produce the ablation chart.")
    st.subheader("4. Where it fails")
    st.markdown((gallery or {}).get("markdown", "Not generated yet."))
    st.subheader("5. Live demo")
    st.write(
        "Open the Detect page and upload a clip. Use a synthetic or public clip on stage, never a private one."
    )
