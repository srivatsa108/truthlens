from __future__ import annotations

import base64

import streamlit as st

from ui.api_client import ApiClient
from ui.common import DISCLAIMER


def render(client: ApiClient) -> None:
    st.header("Approach and results")
    st.info(DISCLAIMER)
    tabs = st.tabs(
        ["Problem", "Evaluation", "Why this model", "Features", "Model card"]
    )
    for tab, kind in zip(
        tabs,
        [
            "problem_understanding",
            "evaluation",
            "model_selection",
            "feature_hypotheses",
            "model_card",
        ],
        strict=True,
    ):
        with tab:
            rep = client.report(kind)
            st.markdown(rep["markdown"].replace("<!-- BEGIN", "<!-- BEGIN"))
            if kind == "evaluation":
                for name, b64 in rep["figures"].items():
                    st.image(base64.b64decode(b64), caption=name, width=420)
