from __future__ import annotations

import base64

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError


def render(client: ApiClient) -> None:
    st.header("Models and settings")
    data = client.models()
    st.write(f"Current version: **{data['current']}**")
    if data["versions"]:
        st.dataframe(
            pd.DataFrame([{"version": v["version"], "model": v["model_name"], "created": v["created"],
                           "AUC": v["metrics"]["nested_auc"]["point"]} for v in data["versions"]]),
            width="stretch",
        )  # fmt: skip
        pick = st.selectbox("Version", [v["version"] for v in data["versions"]])
        a, b, c = st.columns(3)
        try:
            if a.button("Quick verify"):
                st.dataframe(pd.DataFrame(client.verify(pick)), width="stretch")
            if b.button("Promote"):
                client.promote(pick)
                st.success(f"{pick} is now current.")
            if c.button("Rollback"):
                st.success(f"Rolled back to {client.rollback()}.")
        except ApiError as exc:
            st.error(str(exc))
    try:
        figs = client.report("evaluation")["figures"]
    except ApiError:
        figs = {}
    shown = [
        n for n in ("roc.png", "calibration.png", "verdict_confusion.png") if n in figs
    ]
    if shown:
        st.subheader("Out-of-fold curves")
        for col, name in zip(st.columns(len(shown)), shown, strict=True):
            col.image(base64.b64decode(figs[name]), width="stretch")
    st.subheader("Freeze")
    cfg = client.config()
    st.write("Frozen: **yes**" if cfg["frozen"] else "Frozen: **no**")
    phrase = st.text_input("To unfreeze, type UNFREEZE MODEL")
    try:
        if st.button("Freeze model"):
            client.freeze(True)
            st.rerun()
        if st.button("Unfreeze model"):
            client.freeze(False, phrase)
            st.rerun()
    except ApiError as exc:
        st.error(str(exc))
    st.subheader("Effective configuration")
    st.caption(f"SHA-256 {cfg['sha256']}")
    st.json(cfg["config"])
    st.subheader("Audit log")
    st.dataframe(pd.DataFrame(data["audit"]), width="stretch")
