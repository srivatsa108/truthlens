"""TruthLens UI shell. Simplified 4-page layout; keys live in session state only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Make `ui` importable however Streamlit is launched (make ui, or streamlit run ui/app.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui.api_client import ApiClient, ApiError
from ui.common import footer, inject_css
from ui.hero3d import render_hero3d
from ui.views import (
    batch,
    dataset,
    detect,
    models,
    present,
    results,
    train,
)

API_URL = os.environ.get("TRUTHLENS_API_URL", "http://127.0.0.1:8000")


def _admin_hub(client: ApiClient) -> None:
    """One Admin workspace combining dataset audit, batch, training, and models."""
    tab_ds, tab_bt, tab_tr, tab_md = st.tabs(
        ["Dataset audit", "Batch test", "Train & validate", "Models & settings"]
    )
    with tab_ds:
        dataset.render(client)
    with tab_bt:
        batch.render(client)
    with tab_tr:
        train.render(client)
    with tab_md:
        models.render(client)


USER_PAGES = {
    "Detect": detect.render,
    "Results": results.render,
}
ADMIN_PAGES = {
    "Presentation mode": present.render,
    "Admin": _admin_hub,
}


def _model_status(client: ApiClient) -> None:
    """One line in the sidebar so the person always knows which model answers."""
    try:
        s = client.model_summary()
    except ApiError:
        return
    if s.get("available"):
        auc = s["metrics"]["nested_auc"]["point"]
        st.sidebar.caption(f"Live model: **{s['version']}** · test AUC {auc:.2f}")
    else:
        st.sidebar.warning("No trained model yet.")


def _probe_open_api() -> tuple[ApiClient, str] | None:
    """If the API itself has TRUTHLENS_AUTH_DISABLED=true, connect without a key prompt."""
    probe = ApiClient(API_URL, "")
    try:
        role = str(probe.me()["role"])
    except ApiError:
        return None
    return probe, role


def main() -> None:
    st.set_page_config(
        page_title="TruthLens",
        page_icon=None,
        layout="wide",
    )
    inject_css()  # light or dark is Streamlit's choice (menu, top right)

    open_conn = _probe_open_api()
    client: ApiClient | None = None
    role: str | None = None
    if open_conn is not None:
        client, role = open_conn
    else:
        st.sidebar.header("Access")
        key = st.sidebar.text_input(
            "API key",
            type="password",
            key="api_key",
            autocomplete="off",
            help="Kept in this browser session only.",
        )
        if key:
            cand = ApiClient(API_URL, key)
            try:
                role = str(cand.me()["role"])
                client = cand
            except ApiError as exc:
                st.sidebar.error(str(exc))

    last = st.session_state.get("detect_result")
    render_hero3d(
        verdict=last.get("verdict") if isinstance(last, dict) else None,
        p_fake=last.get("p_fake") if isinstance(last, dict) else None,
        height=278,
    )
    if client is None or role is None:
        if not st.session_state.get("api_key"):
            st.info("Enter your API key in the sidebar to begin.")
        footer()
        return
    if open_conn is None:
        st.sidebar.success(f"Signed in as {role}")
    _model_status(client)
    pages = {**USER_PAGES, **(ADMIN_PAGES if role == "admin" else {})}
    choice = st.sidebar.radio("Page", list(pages))
    try:
        pages[choice](client)
    except ApiError as exc:
        st.error(str(exc))
    footer()


main()
