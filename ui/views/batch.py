from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.common import job_panel


def _done(client: ApiClient) -> Any:
    def show(r: dict[str, Any]) -> None:
        if r["valid"]:
            st.success(
                f"predictions.csv passed validation: {r['n']} rows, exact names, values in [0, 1]."
            )
        else:
            st.error("Validation failed: " + "; ".join(r["problems"]))
        sp = r["spread"]
        st.write(
            f"Spread: min {sp['min']:.3f}, max {sp['max']:.3f}, {sp['distinct']} distinct values. Runtime {r['runtime_s']} s."
        )
        if sp["distinct"] <= 1:
            st.warning("Every score is identical. Check the model before submitting.")
        if r["failed"]:
            st.warning(
                f"{len(r['failed'])} file(s) could not be processed and were given the neutral value."
            )
        st.dataframe(
            pd.DataFrame(r["items"]), width="stretch"
        )  # rendered as text, never as HTML
        if r["valid"]:
            try:
                d1, d2 = st.columns(2)
                d1.download_button(
                    "Download predictions.csv",
                    client.batch_csv(),
                    "predictions.csv",
                    "text/csv",
                    type="primary",
                )
                d2.download_button(
                    "Download results (Excel)",
                    client.results_xlsx(),
                    "truthlens_results.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except ApiError as exc:
                st.error(str(exc))

    return show


def render(client: ApiClient) -> None:
    st.header("Batch test")
    folders = {
        f["name"]: f for f in client.folders() if f["name"] in {"testdata", "sample"}
    }
    choice = st.selectbox(
        "Folder (set by the server)",
        list(folders),
        format_func=lambda n: f"{n} ({folders[n]['n_videos']} videos)",
    )
    job_panel(client, "batch", "Run batch", {"folder": choice}, _done(client))
    st.caption("A cancelled run resumes from the saved partial results.")
