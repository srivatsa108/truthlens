"""Shared UI pieces: dark/light 3D glass theme, verdict card, team badge, and job panel."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import streamlit as st

from ui.api_client import ApiClient, ApiError

TEAM_NAME = "Team Gradient Debuggers"
TEAM_MEMBERS = ("Srivatsa Shashikumar", "V Bhargavaramakrishna")
DISCLAIMER = "This is an estimate, not proof. Probabilities come from patterns learned on a small dataset."

VERDICT_COLOURS = {
    "likely real": "#10b981",
    "uncertain": "#f59e0b",
    "likely AI": "#ef4444",
}

_THEME_TOKENS = {
    "dark": """
  color-scheme: dark;
  --tl-bg:
    radial-gradient(900px 420px at 10% -5%, rgba(99, 102, 241, 0.16), transparent 60%),
    radial-gradient(820px 380px at 92% 8%, rgba(34, 211, 238, 0.13), transparent 58%),
    radial-gradient(700px 400px at 50% 100%, rgba(139, 92, 246, 0.10), transparent 65%),
    linear-gradient(180deg, #070b14 0%, #0b1120 48%, #070a12 100%);
  --tl-sidebar: linear-gradient(180deg, rgba(11, 16, 30, 0.94) 0%, rgba(8, 12, 23, 0.98) 100%);
  --tl-border: rgba(148, 163, 184, 0.20);
  --tl-text: #e2e8f0;
  --tl-heading: #f8fafc;
  --tl-muted: rgba(203, 213, 225, 0.78);
  --tl-card-bg: linear-gradient(145deg, rgba(15, 23, 42, 0.86) 0%, rgba(10, 15, 28, 0.92) 100%);
  --tl-card-shadow: 0 22px 44px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.10);
  --tl-step-bg:
    radial-gradient(240px 120px at 0% 0%, rgba(129, 140, 248, 0.16), transparent 72%),
    linear-gradient(155deg, rgba(17, 24, 39, 0.86) 0%, rgba(10, 15, 28, 0.92) 100%);
  --tl-pill-text: #cffafe;
  --tl-input-bg: rgba(15, 23, 42, 0.85);
  --tl-team-bg:
    radial-gradient(200px 90px at 0% 0%, rgba(34, 211, 238, 0.14), transparent 72%),
    rgba(15, 23, 42, 0.74);
  --tl-team-title: linear-gradient(90deg, #a5b4fc, #67e8f9);
  --tl-footer-bg: rgba(15, 23, 42, 0.55);
  --tl-badge-bg: rgba(15, 23, 42, 0.82);
  --tl-info-bg: rgba(30, 58, 138, 0.28);
  --tl-info-text: #dbeafe;
  --tl-band-border: #f8fafc;
  --tl-band-bg: rgba(248, 250, 252, 0.16);
""",
    "light": """
  color-scheme: light;
  --tl-bg:
    radial-gradient(900px 420px at 10% -5%, rgba(99, 102, 241, 0.12), transparent 60%),
    radial-gradient(820px 380px at 92% 8%, rgba(6, 182, 212, 0.12), transparent 58%),
    linear-gradient(180deg, #f8fafc 0%, #eef2f9 55%, #e8eef7 100%);
  --tl-sidebar: linear-gradient(180deg, rgba(255, 255, 255, 0.94) 0%, rgba(241, 245, 252, 0.98) 100%);
  --tl-border: rgba(100, 116, 139, 0.24);
  --tl-text: #1e293b;
  --tl-heading: #0f172a;
  --tl-muted: rgba(51, 65, 85, 0.78);
  --tl-card-bg: linear-gradient(145deg, rgba(255, 255, 255, 0.94) 0%, rgba(241, 245, 252, 0.96) 100%);
  --tl-card-shadow: 0 18px 36px rgba(15, 23, 42, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.9);
  --tl-step-bg:
    radial-gradient(240px 120px at 0% 0%, rgba(99, 102, 241, 0.09), transparent 72%),
    linear-gradient(155deg, rgba(255, 255, 255, 0.94) 0%, rgba(241, 245, 252, 0.96) 100%);
  --tl-pill-text: #0e7490;
  --tl-input-bg: #ffffff;
  --tl-team-bg:
    radial-gradient(200px 90px at 0% 0%, rgba(6, 182, 212, 0.10), transparent 72%),
    rgba(255, 255, 255, 0.92);
  --tl-team-title: linear-gradient(90deg, #4338ca, #0284c7);
  --tl-footer-bg: rgba(255, 255, 255, 0.78);
  --tl-badge-bg: rgba(255, 255, 255, 0.90);
  --tl-info-bg: rgba(219, 234, 254, 0.85);
  --tl-info-text: #1e3a8a;
  --tl-band-border: #0f172a;
  --tl-band-bg: rgba(15, 23, 42, 0.12);
""",
}

_CSS_BODY = """
  accent-color: #6366f1;
}

.stApp {
  background: var(--tl-bg);
  color: var(--tl-text);
}

header[data-testid="stHeader"] {
  background: transparent;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {
  color: var(--tl-text);
}

.block-container {
  padding-top: 4.1rem;
  padding-bottom: 2.5rem;
  max-width: 1240px;
}

/* Frosted glass sidebar */
section[data-testid="stSidebar"] {
  background: var(--tl-sidebar);
  border-right: 1px solid var(--tl-border);
  backdrop-filter: blur(16px);
  color: var(--tl-text);
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
  color: var(--tl-text);
}
section[data-testid="stSidebar"] input {
  background-color: var(--tl-input-bg) !important;
  color: var(--tl-heading) !important;
  border-color: var(--tl-border) !important;
}
section[data-testid="stSidebar"] [data-testid="stTextInputRootElement"],
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-baseweb="input"] > div,
section[data-testid="stSidebar"] [data-baseweb="input"] > div > div,
section[data-testid="stSidebar"] [data-baseweb="input"] button {
  background-color: var(--tl-input-bg) !important;
  border-color: var(--tl-border) !important;
}
section[data-testid="stSidebar"] [data-baseweb="input"] button {
  color: var(--tl-text) !important;
  border: none !important;
}
section[data-testid="stSidebar"] [data-baseweb="input"] button svg,
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg,
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg {
  color: var(--tl-muted) !important;
  stroke: var(--tl-muted) !important;
  fill: none !important;
}
section[data-testid="stSidebar"] [data-baseweb="checkbox"] > div:first-child {
  border: 1px solid var(--tl-border) !important;
}
section[data-testid="stSidebar"] .stRadio > div {
  gap: 0.2rem;
}
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button {
  background-color: var(--tl-input-bg) !important;
  color: var(--tl-text) !important;
  border-color: var(--tl-border) !important;
}
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-pressed="true"],
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"],
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-selected="true"],
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-checked="true"] {
  background: linear-gradient(100deg, #6366f1 0%, #06b6d4 100%) !important;
  color: #ffffff !important;
  border-color: transparent !important;
}
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"] *,
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-selected="true"] *,
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-checked="true"] * {
  color: #ffffff !important;
}

/* Headings and general readable text */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  color: var(--tl-heading);
  letter-spacing: -0.02em;
}
.stApp label, .stApp p, .stApp li {
  color: var(--tl-text);
}
.stApp [data-testid="stCaptionContainer"] {
  color: var(--tl-muted);
}

/* Alerts / info banners (override inner Streamlit dark theme surface) */
div[data-testid="stAlert"],
div[data-testid="stAlertContainer"],
div[data-testid="stAlert"] > div,
div[role="alert"] {
  background: var(--tl-info-bg) !important;
  color: var(--tl-info-text) !important;
  border-radius: 14px;
}
div[data-testid="stAlert"],
div[data-testid="stAlertContainer"] {
  border: 1px solid var(--tl-border) !important;
}
div[data-testid="stAlert"] p,
div[role="alert"] p,
div[data-testid="stAlert"] span,
div[role="alert"] span {
  color: var(--tl-info-text) !important;
}

/* 3D glass verdict banner */
.tl-card {
  position: relative;
  border: 1px solid color-mix(in srgb, var(--tl) 45%, var(--tl-border));
  border-top: 3px solid var(--tl);
  border-radius: 18px;
  padding: 1.3rem 1.5rem 1.15rem 1.5rem;
  margin: 0.25rem 0 1rem 0;
  background:
    radial-gradient(420px 160px at 10% 0%, color-mix(in srgb, var(--tl) 18%, transparent), transparent 70%),
    var(--tl-card-bg);
  box-shadow: var(--tl-card-shadow), 0 0 26px color-mix(in srgb, var(--tl) 16%, transparent);
  backdrop-filter: blur(12px);
  transform-style: preserve-3d;
  transition: transform 0.28s ease, box-shadow 0.28s ease;
}
@media (prefers-reduced-motion: no-preference) {
  .tl-card:hover {
    transform: perspective(900px) rotateX(1.5deg) translateY(-2px);
  }
}
.tl-verdict-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 1rem;
  flex-wrap: wrap;
}
.tl-verdict {
  font-size: 2rem;
  font-weight: 800;
  color: var(--tl);
  letter-spacing: 0.03em;
}
.tl-score-badge {
  font-size: 1.55rem;
  font-weight: 800;
  color: var(--tl-heading);
  padding: 0.15rem 0.7rem;
  border-radius: 12px;
  border: 1px solid color-mix(in srgb, var(--tl) 55%, var(--tl-border));
  background: var(--tl-badge-bg);
}
.tl-sub {
  color: var(--tl-text);
  margin-top: 0.3rem;
  font-size: 0.95rem;
}
.tl-scale {
  position: relative;
  height: 14px;
  border-radius: 999px;
  margin: 1.35rem 0 0.45rem 0;
  background: linear-gradient(90deg, #10b981 0%, #f59e0b 50%, #ef4444 100%);
  box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.35);
}
.tl-band {
  position: absolute;
  top: -5px;
  height: 24px;
  border: 2px solid var(--tl-band-border);
  border-radius: 8px;
  box-sizing: border-box;
  background: var(--tl-band-bg);
  backdrop-filter: blur(4px);
}
.tl-dot {
  position: absolute;
  top: -7px;
  width: 6px;
  height: 28px;
  margin-left: -3px;
  border-radius: 4px;
  background: var(--tl-band-border);
  box-shadow: 0 0 12px var(--tl);
}
.tl-ends {
  display: flex;
  justify-content: space-between;
  font-size: 0.78rem;
  color: var(--tl-muted);
}

/* 3D tilt workflow cards */
.tl-step {
  border: 1px solid var(--tl-border);
  border-radius: 16px;
  padding: 1.15rem 1.1rem;
  height: 100%;
  background: var(--tl-step-bg);
  box-shadow: var(--tl-card-shadow);
  transition: transform 0.24s ease, border-color 0.24s ease;
}
@media (prefers-reduced-motion: no-preference) {
  .tl-step:hover {
    transform: perspective(750px) rotateX(4deg) translateY(-4px);
    border-color: rgba(6, 182, 212, 0.55);
  }
}
.tl-step-num {
  display: inline-block;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  margin-bottom: 0.55rem;
  color: var(--tl-pill-text);
  background: linear-gradient(90deg, rgba(99, 102, 241, 0.24), rgba(34, 211, 238, 0.20));
  border: 1px solid rgba(6, 182, 212, 0.36);
}
.tl-step b {
  display: block;
  font-size: 1.02rem;
  margin-bottom: 0.35rem;
  color: var(--tl-heading);
}
.tl-step p {
  margin: 0;
  font-size: 0.88rem;
  line-height: 1.48;
  color: var(--tl-muted);
}

/* Glass metric cards */
div[data-testid="stMetric"] {
  border: 1px solid var(--tl-border);
  border-radius: 14px;
  padding: 0.8rem 1rem;
  background: var(--tl-card-bg);
  box-shadow: var(--tl-card-shadow);
}
div[data-testid="stMetric"] * {
  color: var(--tl-heading);
}

/* Primary buttons */
button[kind="primary"] {
  background: linear-gradient(100deg, #6366f1 0%, #06b6d4 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.22) !important;
  color: #ffffff !important;
  font-weight: 700 !important;
  border-radius: 11px !important;
  box-shadow: 0 8px 22px rgba(99, 102, 241, 0.32) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}
@media (prefers-reduced-motion: no-preference) {
  button[kind="primary"]:hover:not(:disabled) {
    transform: translateY(-1px);
    box-shadow: 0 12px 28px rgba(34, 211, 238, 0.38) !important;
  }
}

/* File uploader dropzone */
div[data-testid="stFileUploader"] section {
  border-radius: 16px;
  border: 1.5px dashed rgba(99, 102, 241, 0.45);
  background: var(--tl-card-bg);
  color: var(--tl-text);
}
div[data-testid="stFileUploader"] section:hover {
  border-color: #06b6d4;
}

/* Tabs */
button[data-baseweb="tab"] {
  border-radius: 10px 10px 0 0;
  font-weight: 600;
  color: var(--tl-text);
}

/* Sidebar team card (single source of team/member names) */
.tl-team-side {
  margin-top: 1.4rem;
  padding: 0.85rem 0.9rem;
  border-radius: 14px;
  border: 1px solid rgba(99, 102, 241, 0.30);
  background: var(--tl-team-bg);
  font-size: 0.82rem;
  line-height: 1.5;
  color: var(--tl-text);
}
.tl-team-side strong {
  display: block;
  font-size: 0.76rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  background: var(--tl-team-title);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  margin-bottom: 0.3rem;
}

/* Minimal footer without repeating names */
.tl-footer {
  margin-top: 2.2rem;
  padding: 0.75rem 1.1rem;
  border-radius: 12px;
  border: 1px solid var(--tl-border);
  background: var(--tl-footer-bg);
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.5rem;
  font-size: 0.80rem;
  color: var(--tl-muted);
}
</style>
"""


def inject_css(theme: str = "dark") -> None:
    """Inject glassmorphism + 3D CSS tokens for the selected theme ('dark' or 'light')."""
    tokens = _THEME_TOKENS["light"] if theme == "light" else _THEME_TOKENS["dark"]
    st.markdown(f"<style>\n:root {{{tokens}{_CSS_BODY}", unsafe_allow_html=True)


def team_sidebar_badge() -> None:
    """Compact Team Gradient Debuggers credit pinned inside the sidebar (only place names appear)."""
    members_html = "<br>".join(html.escape(m) for m in TEAM_MEMBERS)
    st.sidebar.markdown(
        f"""<div class="tl-team-side">
<strong>{html.escape(TEAM_NAME)}</strong>
{members_html}
</div>""",
        unsafe_allow_html=True,
    )


def team_footer() -> None:
    """Minimal footer without duplicating team member names."""
    st.markdown(
        '<div class="tl-footer">'
        "<span>TruthLens &middot; Local Synthetic-Video Detector</span>"
        "<span>Estimate, not proof</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def verdict_card(
    verdict: str, p_fake: float, band: tuple[float, float], headline: str
) -> None:
    """3D glass verdict banner with gradient gauge, uncertainty band, and score marker.

    Only fixed colours and clamped numbers go into the markup; text is escaped.
    """
    colour = VERDICT_COLOURS.get(verdict, "#64748b")
    p = min(max(float(p_fake), 0.0), 1.0) * 100
    lo = min(max(float(band[0]), 0.0), 1.0) * 100
    hi = min(max(float(band[1]), 0.0), 1.0) * 100
    st.markdown(
        f"""<div class="tl-card" style="--tl:{colour}">
<div class="tl-verdict-row">
  <div class="tl-verdict">{html.escape(verdict.upper())}</div>
  <div class="tl-score-badge">{p:.0f}% AI</div>
</div>
<div class="tl-sub">Estimated probability the video is AI-generated. {html.escape(headline)}</div>
<div class="tl-scale"><div class="tl-band" style="left:{lo:.1f}%;width:{max(hi - lo, 0.5):.1f}%"></div>
<div class="tl-dot" style="left:{p:.1f}%"></div></div>
<div class="tl-ends"><span>0% likely real</span><span>needle = score &middot; box = uncertainty band</span><span>100% likely AI</span></div>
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
