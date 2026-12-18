"""Shared UI pieces: the job panel with polling, progress and cancel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from ui.api_client import ApiClient, ApiError

DISCLAIMER = "This is an estimate, not proof. Probabilities come from patterns learned on a small dataset."

VERDICT_COLOURS = {
    "likely real": "#1a7f4b",
    "uncertain": "#b7791f",
    "likely AI": "#c0392b",
}

_CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.tl-card {border: 1px solid rgba(128,128,128,.28); border-left: 8px solid var(--tl);
  border-radius: 10px; padding: 1rem 1.25rem; margin: .25rem 0 1rem 0;
  background: rgba(128,128,128,.06);}
.tl-verdict {font-size: 2rem; font-weight: 700; color: var(--tl); letter-spacing: .02em;}
.tl-sub {opacity: .8; margin-top: .15rem;}
.tl-scale {position: relative; height: 14px; border-radius: 7px; margin: 1.4rem 0 .35rem 0;
  background: linear-gradient(90deg,#1a7f4b 0%,#b7791f 50%,#c0392b 100%); opacity: .9;}
.tl-band {position: absolute; top: -4px; height: 22px; border: 2px solid currentColor;
  border-radius: 6px; box-sizing: border-box; opacity: .65;}
.tl-dot {position: absolute; top: -6px; width: 6px; height: 26px; margin-left: -3px;
  border-radius: 3px; background: currentColor;}
.tl-ends {display: flex; justify-content: space-between; font-size: .8rem; opacity: .7;}
.tl-step {border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: .9rem 1rem;
  height: 100%;}
.tl-step b {display: block; margin-bottom: .2rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def verdict_card(
    verdict: str, p_fake: float, band: tuple[float, float], headline: str
) -> None:
    """Verdict banner with a 0-100% scale, the uncertainty band and the score marker.

    Only fixed colours and clamped numbers go into the markup; text is escaped.
    """
    import html

    colour = VERDICT_COLOURS.get(verdict, "#6b7280")
    p = min(max(float(p_fake), 0.0), 1.0) * 100
    lo = min(max(float(band[0]), 0.0), 1.0) * 100
    hi = min(max(float(band[1]), 0.0), 1.0) * 100
    st.markdown(
        f"""<div class="tl-card" style="--tl:{colour}">
<div class="tl-verdict">{html.escape(verdict.upper())}</div>
<div class="tl-sub">{p:.0f}% probability the video is AI-generated. {html.escape(headline)}</div>
<div class="tl-scale"><div class="tl-band" style="left:{lo:.1f}%;width:{max(hi - lo, 0.5):.1f}%"></div>
<div class="tl-dot" style="left:{p:.1f}%"></div></div>
<div class="tl-ends"><span>0% real</span><span>marker = score, box = uncertainty band</span><span>100% AI</span></div>
</div>""",
        unsafe_allow_html=True,
    )


def job_panel(
    client: ApiClient,
    kind: str,
    label: str,
    params: dict[str, Any] | None = None,
    on_done: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Start button, live progress, cancel, and a result callback."""
    key = f"job_{kind}"
    cols = st.columns([1, 1, 4])
    if cols[0].button(label, key=f"start_{kind}"):
        try:
            st.session_state[key] = client.start_job(kind, params)
        except ApiError as exc:
            st.error(str(exc))
    job_id = st.session_state.get(key)
    if not job_id:
        return
    if cols[1].button("Cancel", key=f"cancel_{kind}"):
        try:
            client.cancel(job_id)
        except ApiError as exc:
            st.warning(str(exc))

    @st.fragment(run_every=2)
    def status() -> None:
        try:
            job = client.job(job_id)
        except ApiError as exc:
            st.error(str(exc))
            return
        st.progress(float(job["progress"]), text=f"{job['status']}: {job['message']}")
        if job["log_tail"]:
            st.code(job["log_tail"], language="text")
        if job["status"] == "failed":
            st.error(job["error"] or "The job failed.")
        elif job["status"] == "cancelled":
            st.warning("Cancelled.")
        elif job["status"] == "done" and on_done:
            on_done(job["result"] or {})

    status()
