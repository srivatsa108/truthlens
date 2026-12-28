from __future__ import annotations

import base64
from typing import Any

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.common import DISCLAIMER, verdict_card

HOW_IT_WORKS = [
    (
        "1. Add a video",
        "Drop in a short clip or paste a link to one. It is deleted after analysis.",
    ),
    (
        "2. Analyse",
        "We read 8 frames from the first 2 seconds with TraceNet, our own network trained from scratch: picture, noise residual and change over time.",
    ),
    (
        "3. Read the verdict",
        "You get a calibrated verdict, uncertainty band, frame-by-frame timeline, and a warning when different crops of the clip disagree.",
    ),
]


def _bullets(items: list[dict[str, Any]], empty: str) -> None:
    for e in items:
        st.markdown(f"- {e['sentence']}")
    if not items:
        st.caption(empty)


def _timeline(j: dict[str, Any]) -> None:
    """Per-frame AI score across the clip: what the model saw, frame by frame."""
    scores = j["frame_scores"]
    st.subheader("Frame-by-frame AI score")
    st.caption(
        "Each sampled frame is scored on its own. Above 0.5 leans AI, below leans real. "
        "The verdict uses all frames together."
    )
    st.line_chart(
        pd.DataFrame(
            {"AI score": scores, "0.5 line": [0.5] * len(scores)},
            index=pd.RangeIndex(1, len(scores) + 1, name="frame"),
        ),
        height=220,
    )
    st.info(j["counterfactual"])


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
    b.metric("Test ROC-AUC", f"{m['cv_auc']:.2f}")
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
    has_cam = any(f.get("cam_thumb") for f in frames)
    if has_cam:
        st.caption(
            "**Grad-CAM:** warm/red regions influenced the score most. This shows what the "
            "model looked at, not where a video was edited. Heat on the background, "
            "microphone or captions, not the face, means the score is driven by the scene "
            "and should be trusted less."
        )
    cols = st.columns(min(4, len(frames)))
    for i, f in enumerate(frames):
        col = cols[i % len(cols)]
        col.image(base64.b64decode(f["thumb"]), caption=f["reason"], width="stretch")
        if f.get("cam_thumb"):
            col.image(
                base64.b64decode(f["cam_thumb"]),
                caption=f"Frame {f['index'] + 1} · Grad-CAM",
                width="stretch",
            )


def _analysis(j: dict[str, Any]) -> None:
    """Video facts, sampling, checks and the reasons, grouped in tabs."""
    info, samp = j.get("video_info") or {}, j.get("sampling") or {}
    checks, why = j.get("verification") or [], j.get("reasoning") or []
    contrib = j.get("contributions") or {}
    if not (info or checks or why):
        return
    st.subheader("Video analysis")
    t_why, t_vid, t_chk = st.tabs(
        ["Why this result", "Video and sampling", "Checks run"]
    )
    with t_why:
        for line in why:
            st.markdown(f"- {line}")
        if contrib:
            st.caption(
                "How each part of the model pushed the score. Positive is toward AI, "
                "negative toward real. The bars add up to the final log-odds "
                "(before the 2% to 98% limit)."
            )
            st.bar_chart(
                pd.DataFrame({"push toward AI": contrib}), horizontal=True, height=220
            )
    with t_vid:
        if info:
            a, b, c, d = st.columns(4)
            a.metric("Duration", f"{info.get('duration_s', 0):.1f} s")
            b.metric("Frame rate", f"{info.get('fps', 0):.1f} fps")
            c.metric("Resolution", f"{info.get('width', 0)}x{info.get('height', 0)}")
            d.metric(
                "Total frames", f"{samp.get('frames_total', info.get('n_frames', '?'))}"
            )
            e, f, g, h = st.columns(4)
            e.metric("Frames sampled", f"{samp.get('frames_sampled', 0)}")
            rate = samp.get("sampling_rate_hz")
            f.metric("Sampling rate", f"{rate:.2f} per s" if rate else "n/a")
            g.metric("Spacing", f"every {samp.get('every_nth_frame', '?')} frames")
            h.metric("Share of frames", f"{samp.get('share_of_frames', 0):.1%}")
            st.caption(
                (
                    f"Frames are spread evenly over the first {samp['seconds_examined']} seconds. "
                    if samp.get("seconds_examined")
                    else "Frames are spread evenly over the whole clip. "
                )
                + f"Codec {info.get('codec', '?')}, "
                f"{info.get('bitrate', 0) / 1000:.0f} kbit/s, "
                f"{'with' if info.get('n_audio_streams') else 'no'} audio "
                "(audio is not used by the model)."
            )
            if samp.get("timestamps_s"):
                st.caption(
                    "Sampled at (seconds): "
                    + ", ".join(f"{t:g}" for t in samp["timestamps_s"])
                )
        else:
            st.info("No video details for this model.")
    with t_chk:
        if checks:
            ok = sum(1 for c in checks if c["ok"])
            st.caption(f"{ok} of {len(checks)} checks passed.")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Status": ["OK" if c["ok"] else "CHECK" for c in checks],
                        "Check": [c["check"] for c in checks],
                        "Detail": [c["detail"] for c in checks],
                    }
                ),
                hide_index=True,
                width="stretch",
            )


def _show(res: dict[str, Any]) -> None:
    j = res["justification"]
    lo, hi = res["confidence_band"]
    first = (j["evidence_for"] or [{"sentence": ""}])[0]["sentence"]
    verdict_card(res["verdict"], res["p_fake"], (lo, hi), f"Band {lo:.0%} to {hi:.0%}.")
    if j["reliability"]["outside_training"]:
        st.warning(j["reliability"]["novelty_note"])
    for qw in j["reliability"]["quality_warnings"]:
        st.warning(qw)
    if first:
        st.markdown(f"**Main reason:** {first}")
    elif j.get("counterfactual"):
        st.markdown(f"**Summary:** {j['counterfactual']}")
    st.caption(DISCLAIMER)
    _analysis(j)
    if j.get("frames"):
        _frames(j)
    with st.expander("Technical details (timeline, reliability, model stats & report)"):
        why, rel, model = st.tabs(["Frame timeline", "How reliable", "Model card"])
        with why:
            if j.get("frame_scores"):
                _timeline(j)
            else:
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
        st.caption(j["band_note"])
        st.download_button(
            "Download report (HTML)",
            res["report_html"],
            "truthlens_report.html",
            "text/html",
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
    st.caption("Is this video real or AI-generated? Upload a clip or paste a link.")
    left, right = st.columns([2, 3], gap="large")
    up, link = None, ""
    with left:
        from_link = (
            st.radio("Source", ["Upload a file", "Paste a link"], horizontal=True)
            == "Paste a link"
        )
        if from_link:
            link = st.text_input(
                "Link to a video file (mp4, mov or webm)",
                placeholder="https://example.com/clip.mp4",
                help="The video file itself. YouTube and social media pages do not work.",
            ).strip()
        else:
            up = st.file_uploader(
                "Upload a short video (mp4, mov or webm)", type=["mp4", "mov", "webm"]
            )
            if up is not None:
                st.video(up)
        check = st.checkbox(
            "Also run the stability check",
            help="Re-scores re-encoded copies to see if the verdict holds. Slower.",
        )
        ready = bool(link) if from_link else up is not None
        go = st.button("Analyse", type="primary", disabled=not ready)
        if not ready:
            st.caption("Choose a video to enable analysis.")
    if ready and go:
        try:
            with right, st.spinner("Analysing. The video is deleted afterwards."):
                if from_link:
                    res, name = client.analyze_url(link, check), link
                else:
                    res, name = client.analyze(up.name, up.getvalue(), check), up.name
                st.session_state["detect_result"] = res
                st.session_state["detect_name"] = name
        except ApiError as exc:
            st.session_state.pop("detect_result", None)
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
