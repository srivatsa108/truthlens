from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient
from ui.common import job_panel


def _show(r: dict[str, Any]) -> None:
    c = r.get("class_counts", {})
    a, b, d = st.columns(3)
    a.metric("Real videos", c.get("real", 0))
    b.metric("AI videos", c.get("fake", 0))
    d.metric("Quarantined", len(r.get("quarantined", [])))
    if r.get("quarantined"):
        st.dataframe(pd.DataFrame(r["quarantined"]), use_container_width=True)
    if "metadata_only" in r:
        st.subheader("Shortcut check: metadata-only model")
        st.dataframe(
            pd.DataFrame(r["metadata_only"]).T.rename_axis("model"),
            use_container_width=True,
        )
        st.caption(
            "An AUC far above 0.5 means file metadata alone separates the classes: a shortcut, not detection."
        )
        st.write(
            f"Groups inferred: **{r['n_groups']}**. Largest sizes: {r['group_sizes'][:8]}"
        )
        st.write(
            f"Duplicates inside a set: {len(r['duplicates_within'])}; sample/training overlap: {len(r['sample_training_overlap'])}"
        )
        st.subheader("Per-class summary (mean, std)")
        st.dataframe(
            pd.DataFrame(
                {
                    k: {
                        "real": f"{v['real'][0]:.4g} ± {v['real'][1]:.3g}",
                        "AI": f"{v['fake'][0]:.4g} ± {v['fake'][1]:.3g}",
                    }
                    for k, v in r["summary"].items()
                }
            ).T,
            use_container_width=True,
        )
    else:
        st.info(
            "Not enough readable training videos for the full audit. Add the training folders and run again."
        )


def render(client: ApiClient) -> None:
    st.header("Dataset")
    st.dataframe(pd.DataFrame(client.folders()), use_container_width=True)
    job_panel(client, "audit", "Run data audit", on_done=_show)
