"""Shared UI pieces: the job panel with polling, progress and cancel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from ui.api_client import ApiClient, ApiError

DISCLAIMER = "This is an estimate, not proof. Probabilities come from patterns learned on a small dataset."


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
