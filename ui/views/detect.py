from __future__ import annotations

import base64
from typing import Any

import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.common import DISCLAIMER, verdict_card

HOW_IT_WORKS = [
    (
        "1. Upload",
        "Drop in a short clip. It is analysed on this machine and never uploaded elsewhere.",
    ),
    (
        "2. Analyse",
        "We sample frames and short windows, then measure motion, noise, texture, colour and compression traces.",
    ),
    (
        "3. Read the verdict",
        "You get a probability, an uncertainty band and the evidence for and against.",
    ),
]


def _bullets(items: list[dict[str, Any]], empty: str) -> None:
    for e in items:
        st.markdown(f"- {e['sentence']}")
    if not items:
        st.caption(empty)


def _reliability(j: dict[str, Any]) -> None:
    r = j["reliability"]
    (st.warning if r["outside_training"] else st.success)(r["novelty_note"])
    for w in r["quality_warnings"]:
        st.warning(w)
    st.write(r["calibration_statement"])
    if r.get("stability"):
        (st.success if r["stability"]["stable"] else st.error)(r["stability"]["note"])
        st.dataframe(r["stability"]["variants"], width="stretch")


def _model(j: dict[str, Any]) -> None:
    m = j["model_level"]
    a, b, c = st.columns(3)
    a.metric("Model", f"{m['model_name']} ({m['version']})")
    b.metric("Grouped-CV ROC-AUC", f"{m['cv_auc']:.2f}")
    c.metric("95% interval", f"{m['cv_auc_ci'][0]:.2f} to {m['cv_auc_ci'][1]:.2f}")
    st.write(m["reason"])
    st.markdown("**Known limitations**")
    for lim in m["limitations"]:
        st.markdown(f"- {lim}")


def _frames(j: dict[str, Any]) -> None:
    frames = j["frames"]
    if not frames:
        st.caption("No frames were highlighted.")
        return
    cols = st.columns(min(4, len(frames)))
    for i, f in enumerate(frames):
        cols[i % len(cols)].image(base64.b64decode(f["thumb"]), caption=f["reason"])


def _show(res: dict[str, Any]) -> None:
    j = res["justification"]
    lo, hi = res["confidence_band"]
    first = (j["evidence_for"] or [{"sentence": ""}])[0]["sentence"]
    verdict_card(res["verdict"], res["p_fake"], (lo, hi), f"Band {lo:.0%} to {hi:.0%}.")
    if first:
        st.markdown(f"**Main reason:** {first}")
    st.caption(f"{j['band_note']} {DISCLAIMER}")
    why, rel, model, frames = st.tabs(
        ["Why this verdict", "How reliable", "Why this model", "Frames"]
    )
    with why:
        left, right = st.columns(2)
        with left:
            st.subheader("Supports the verdict")
            _bullets(j["evidence_for"], "Nothing notable.")
        with right:
            st.subheader("Argues against it")
            _bullets(j["counter_evidence"], "Nothing notable.")
        st.info(j["counterfactual"])
    with rel:
        _reliability(j)
    with model:
        _model(j)
    with frames:
        _frames(j)
    st.download_button(
        "Download report (HTML)",
        res["report_html"],
        "truthlens_report.html",
        "text/html",
        type="primary",
    )


def _how_it_works() -> None:
    cols = st.columns(3, gap="medium")
    for idx, (col, (title, body)) in enumerate(
        zip(cols, HOW_IT_WORKS, strict=True), start=1
    ):
        clean_title = title.split(". ", 1)[-1]
        col.markdown(
            f'<div class="tl-step">'
            f'<span class="tl-step-num">Step 0{idx}</span>'
            f"<b>{clean_title}</b>"
            f"<p>{body}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )


def render(client: ApiClient) -> None:
    st.header("Detect")
    st.caption("Is this video real or AI-generated? Upload a clip to find out.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        up = st.file_uploader(
            "Upload a short video (mp4, mov or webm)", type=["mp4", "mov", "webm"]
        )
        if up is not None:
            st.video(up)
        check = st.checkbox(
            "Also run the stability check",
            help="Re-scores re-encoded copies to see if the verdict holds. Slower.",
        )
        go = st.button("Analyse", type="primary", disabled=up is None)
        if up is None:
            st.caption("Choose a video to enable analysis.")
    if up is not None and go:
        try:
            with (
                right,
                st.spinner("Analysing locally. The video never leaves this machine."),
            ):
                st.session_state["detect_result"] = client.analyze(
                    up.name, up.getvalue(), check
                )
                st.session_state["detect_name"] = up.name
        except ApiError as exc:
            right.error(str(exc))
    with right:
        if "detect_result" in st.session_state:
            st.caption(
                f"Result for {st.session_state.get('detect_name', 'the last video')}"
            )
            _show(st.session_state["detect_result"])
        else:
            st.subheader("How it works")
            _how_it_works()
