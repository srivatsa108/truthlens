from __future__ import annotations

import base64
from typing import Any

import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.common import DISCLAIMER

BADGE = {"likely real": "green", "uncertain": "orange", "likely AI": "red"}


def _evidence(items: list[dict[str, Any]]) -> None:
    for e in items:
        st.markdown(f"- {e['sentence']}")
    if not items:
        st.write("None.")


def _show(res: dict[str, Any]) -> None:
    j = res["justification"]
    st.markdown(f"### :{BADGE.get(res['verdict'], 'gray')}[{res['verdict'].upper()}]")
    c1, c2 = st.columns([2, 3])
    c1.metric("Probability the video is AI-generated", f"{res['p_fake']:.0%}")
    c2.progress(min(max(res["p_fake"], 0.0), 1.0))
    lo, hi = res["confidence_band"]
    c2.caption(f"Uncertainty band {lo:.0%} to {hi:.0%}. {j['band_note']}")
    st.info(DISCLAIMER)
    why, rel, model, frames = st.tabs(
        ["Why this verdict", "How reliable", "Why this model", "Frames"]
    )
    with why:
        st.subheader("Evidence for the verdict")
        _evidence(j["evidence_for"])
        st.subheader("What argues against it")
        _evidence(j["counter_evidence"])
        st.caption(j["counterfactual"])
    with rel:
        r = j["reliability"]
        (st.warning if r["outside_training"] else st.success)(r["novelty_note"])
        for w in r["quality_warnings"]:
            st.warning(w)
        st.write(r["calibration_statement"])
        if r.get("stability"):
            (st.success if r["stability"]["stable"] else st.error)(
                r["stability"]["note"]
            )
            st.dataframe(r["stability"]["variants"], use_container_width=True)
    with model:
        m = j["model_level"]
        st.write(
            f"**{m['model_name']}** ({m['version']}). Grouped-CV ROC-AUC {m['cv_auc']:.2f} (95% CI {m['cv_auc_ci'][0]:.2f} to {m['cv_auc_ci'][1]:.2f})."
        )
        st.write(m["reason"])
        st.write("Known limitations:")
        for lim in m["limitations"]:
            st.markdown(f"- {lim}")
    with frames:
        for f in j["frames"]:
            st.image(base64.b64decode(f["thumb"]), caption=f["reason"])
    st.download_button(
        "Download report (HTML)",
        res["report_html"],
        "truthlens_report.html",
        "text/html",
    )


def render(client: ApiClient) -> None:
    st.header("Detect")
    up = st.file_uploader(
        "Upload a short video (mp4, mov or webm)", type=["mp4", "mov", "webm"]
    )
    check = st.checkbox("Also run the stability check (slower)")
    if up is not None and st.button("Analyse"):
        try:
            with st.spinner("Analysing locally. The video never leaves this machine."):
                st.session_state["detect_result"] = client.analyze(
                    up.name, up.getvalue(), check
                )
        except ApiError as exc:
            st.error(str(exc))
    if "detect_result" in st.session_state:
        _show(st.session_state["detect_result"])
