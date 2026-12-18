"""TruthLens UI shell. Holds no keys: the person types theirs in the sidebar."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Make `ui` importable however Streamlit is launched (make ui, or streamlit run ui/app.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui.api_client import ApiClient, ApiError
from ui.common import inject_css
from ui.views import approach, batch, dataset, detect, models, present, train

API_URL = os.environ.get("TRUTHLENS_API_URL", "http://127.0.0.1:8000")
USER_PAGES = {"Detect": detect.render, "Approach and results": approach.render}
ADMIN_PAGES = {
    "Dataset": dataset.render,
    "Train and validate": train.render,
    "Batch test": batch.render,
    "Models and settings": models.render,
    "Presentation mode": present.render,
}


def _model_status(client: ApiClient) -> None:
    """One line in the sidebar so the person always knows which model answers."""
    try:
        s = client.model_summary()
    except ApiError:
        return
    if s.get("available"):
        auc = s["metrics"]["nested_auc"]["point"]
        st.sidebar.caption(
            f"Model {s['version']} ({s['model_name']}), CV AUC {auc:.2f}"
        )
    else:
        st.sidebar.warning("No trained model yet.")


def main() -> None:
    st.set_page_config(page_title="TruthLens", page_icon=None, layout="wide")
    inject_css()
    st.title("TruthLens")
    st.caption("Real or AI? An explainable detector for synthetic video.")
    st.sidebar.header("Access")
    key = st.sidebar.text_input(
        "API key",
        type="password",
        key="api_key",
        autocomplete="off",
        help="Kept in this browser session only.",
    )
    if not key:
        st.info("Enter your API key in the sidebar to begin.")
        return
    client = ApiClient(API_URL, key)
    try:
        role = client.me()["role"]
    except ApiError as exc:
        st.sidebar.error(str(exc))
        return
    st.sidebar.success(f"Signed in as {role}")
    _model_status(client)
    pages = {**USER_PAGES, **(ADMIN_PAGES if role == "admin" else {})}
    choice = st.sidebar.radio("Page", list(pages))
    try:
        pages[choice](client)
    except ApiError as exc:
        st.error(str(exc))


main()
