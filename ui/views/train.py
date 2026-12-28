from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.common import job_panel


def _eda(r: dict[str, Any]) -> None:
    st.write(
        f"Features extracted for {r['n_ok']} videos; failures: {len(r['failures'])}."
    )
    if r.get("eda"):
        st.subheader("Strongest single features")
        st.dataframe(
            pd.DataFrame(r["eda"]["top"])[["feature", "auc", "d", "direction"]],
            width="stretch",
        )


def _saved(result: dict[str, Any]) -> None:
    st.success(f"Saved {result.get('version')} ({result.get('model')}).")


def _show_json(result: dict[str, Any]) -> None:
    st.json(result)


def render(client: ApiClient) -> None:
    st.header("Train and validate")
    s = client.model_summary()
    if s.get("available"):
        m = s["metrics"]["nested_auc"]
        st.success(
            f"Current model {s['version']}: {s['model_name']}. ROC-AUC {m['point']:.3f} (95% CI {m['ci95'][0]:.3f} to {m['ci95'][1]:.3f})."
        )
        if s.get("comparison"):
            comp = pd.DataFrame(s["comparison"]).T[["auc_mean", "auc_std"]]
            if s.get("nested"):
                comp["nested_auc_mean"] = pd.Series(
                    {k: v["auc_mean"] for k, v in s["nested"].items()}
                )
            st.dataframe(comp.rename_axis("candidate"), width="stretch")
        st.caption(s["selection_reason"])
        try:
            st.download_button(
                "Download results (Excel)",
                client.results_xlsx(),
                "truthlens_results.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        except ApiError as exc:
            st.warning(str(exc))
    st.subheader("1. Extract features")
    job_panel(
        client, "extract", "Extract features (training data)", {"folder": "data"}, _eda
    )
    st.subheader("2. Train, compare and calibrate")
    job_panel(
        client,
        "train",
        "Train model",
        on_done=_saved,
    )
    st.subheader("3. Statistical rigour")
    job_panel(
        client,
        "evaluate",
        "Run intervals, permutation test, ablation",
        on_done=_show_json,
    )
