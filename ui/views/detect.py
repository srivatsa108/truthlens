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
        "Drop in short clips or paste a link. Videos are deleted after analysis.",
    ),
    (
        "2. Analyse",
        "TraceNet, our own network trained from scratch, reads up to three 2 second windows: picture, noise residual and change over time.",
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
            "model looked at, not where a video was edited."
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
                    f"{samp['windows']} window(s), {samp['seconds_examined']} s in total. "
                    if samp.get("windows")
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


def _provenance(res: dict[str, Any]) -> None:
    """What the file says about itself, kept apart from the model's verdict."""
    prov = res.get("provenance")
    if not prov:
        return
    cred, tags = prov.get("credentials"), prov.get("tags") or {}
    if prov.get("ai_declared"):
        st.error(
            "**The file declares itself AI-generated** in its Content Credentials "
            f"(signature state: {cred['state']})."
        )
    with st.expander("What the file says about itself", expanded=bool(cred)):
        if cred:
            st.markdown(
                f"**Content Credentials (C2PA):** made with {cred['made_with']}, signed by "
                f"{cred['signed_by']}. Signature state: {cred['state']}."
            )
        else:
            st.markdown(
                "**Content Credentials (C2PA):** none found. Most videos have none and "
                "re-uploading usually removes them, so this says nothing either way."
            )
        if tags:
            st.json(tags)
            st.caption("Tags are plain text that anyone can change.")


def _feedback(
    client: ApiClient, res: dict[str, Any], video: tuple[str, bytes] | None, key: str
) -> None:
    done = f"feedback_done_{key}"
    if st.session_state.get(done):
        st.success("Thank you. Your answer was saved.")
        return
    with st.expander("Was this right? Tell us"):
        answer = st.radio(
            "What is this video really?",
            ["Real", "AI-generated", "Not sure"],
            index=None,
            key=f"answer_{key}",
        )
        consent = video is not None and st.checkbox(
            "You may keep a copy of this video to improve the model",
            key=f"consent_{key}",
        )
        st.caption("Without the box ticked, only your answer and the score are stored.")
        if st.button("Send", key=f"send_{key}", disabled=answer is None):
            fields = {
                "answer": {"Real": "real", "AI-generated": "ai"}.get(
                    str(answer), "unsure"
                ),
                "verdict": res["verdict"],
                "p_fake": f"{res['p_fake']:.4f}",
                "model": res["justification"]["model_level"]["version"],
                "consent": "true" if consent else "false",
            }
            try:
                client.feedback(fields, video if consent else None)
                st.session_state[done] = True
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))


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
    elif j.get("reasoning"):
        st.markdown(f"**Summary:** {j['reasoning'][0]}")
    st.caption(DISCLAIMER)
    st.download_button(
        "Download report (HTML)",
        res["report_html"],
        "truthlens_report.html",
        "text/html",
        icon=":material/download:",
    )
    _provenance(res)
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


MAX_FILES = 5
Result = dict[str, Any]


def _run(client: ApiClient, ups: list[Any], link: str, check: bool, right: Any) -> None:
    """Analyse the link, or each file in turn; one bad file does not stop the rest."""
    jobs: list[tuple[str, bytes | None]] = (
        [(link, None)] if link else [(u.name, u.getvalue()) for u in ups]
    )
    done: list[tuple[str, Result, bytes | None]] = []
    with right, st.spinner("Analysing. Videos are deleted afterwards."):
        for name, data in jobs:
            try:
                res = (
                    client.analyze_url(name, check)
                    if data is None
                    else client.analyze(name, data, check)
                )
                done.append((name, res, data))
            except ApiError as exc:
                st.error(f"{name}: {exc}" if len(jobs) > 1 else str(exc))
    st.session_state["detect_results"] = done
    st.session_state["detect_run"] = st.session_state.get("detect_run", 0) + 1
    if done:
        st.session_state["detect_result"] = done[0][1]
    else:
        st.session_state.pop("detect_result", None)


def _results(client: ApiClient) -> None:
    done = st.session_state["detect_results"]
    pick = 0
    if len(done) > 1:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "video": n,
                        "verdict": r["verdict"],
                        "AI score": f"{r['p_fake']:.0%}",
                    }
                    for n, r, _ in done
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        pick = st.selectbox(
            "Show details for", range(len(done)), format_func=lambda i: done[i][0]
        )
    name, res, data = done[pick]
    st.session_state["detect_result"] = res
    st.caption(f"Result for {name}")
    _show(res)
    video = (name, data) if data is not None else None
    _feedback(client, res, video, f"{st.session_state['detect_run']}_{pick}")


def render(client: ApiClient) -> None:
    st.header("Detect")
    st.caption("Is this video real or AI-generated? Upload clips or paste a link.")
    left, right = st.columns([2, 3], gap="large")
    ups: list[Any] = []
    link = ""
    with left:
        from_link = (
            st.radio("Source", ["Upload a file", "Paste a link"], horizontal=True)
            == "Paste a link"
        )
        if from_link:
            link = st.text_input(
                "Link to a video",
                placeholder="https://youtube.com/... or https://example.com/clip.mp4",
                help="A video file, or a page on YouTube, Vimeo, TikTok, Instagram, X, "
                "Facebook or Reddit. Only the first 30 seconds are used.",
            ).strip()
        else:
            ups = st.file_uploader(
                f"Upload up to {MAX_FILES} short videos (mp4, mov or webm)",
                type=["mp4", "mov", "webm"],
                accept_multiple_files=True,
            )
            if len(ups) == 1:
                st.video(ups[0])
            if len(ups) > MAX_FILES:
                st.warning(f"Only the first {MAX_FILES} are analysed.")
                ups = ups[:MAX_FILES]
        check = st.checkbox(
            "Also run the stability check",
            help="Re-scores altered copies to see if the verdict holds. Slower.",
        )
        ready = bool(link) if from_link else bool(ups)
        go = st.button("Analyse", type="primary", disabled=not ready)
        if not ready:
            st.caption("Choose a video to enable analysis.")
    if ready and go:
        _run(client, ups, link, check, right)
    with right:
        if st.session_state.get("detect_results"):
            _results(client)
        else:
            st.subheader("How it works")
            _how_it_works()
