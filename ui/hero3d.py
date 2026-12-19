"""Offline interactive 3D hero banner (Canvas geodesic neural lens, zero CDN)."""

from __future__ import annotations

import html
import json

import streamlit.components.v1 as components

_DARK_ACCENT = {
    "likely real": ("#34d399", "#06b6d4"),
    "uncertain": ("#fbbf24", "#f97316"),
    "likely AI": ("#f87171", "#ec4899"),
}
_LIGHT_ACCENT = {
    "likely real": ("#059669", "#0284c7"),
    "uncertain": ("#d97706", "#ea580c"),
    "likely AI": ("#dc2626", "#db2777"),
}
_DEFAULT_DARK = ("#818cf8", "#22d3ee")
_DEFAULT_LIGHT = ("#4f46e5", "#0891b2")


def render_hero3d(
    verdict: str | None = None,
    p_fake: float | None = None,
    height: int = 278,
    theme: str = "dark",
) -> None:
    """Render a responsive, 100% offline 3D glass hero matching dark or light mode."""
    is_light = theme == "light"
    scheme = "light" if is_light else "dark"
    palette = _LIGHT_ACCENT if is_light else _DARK_ACCENT
    default = _DEFAULT_LIGHT if is_light else _DEFAULT_DARK
    c1, c2 = palette.get(verdict or "", default)

    status_label = "ENGINE READY · LOCAL"
    if verdict is not None and p_fake is not None:
        pct = min(max(float(p_fake), 0.0), 1.0) * 100
        status_label = f"{verdict.upper()} · {pct:.0f}% AI PROB"

    cfg = json.dumps(
        {
            "c1": c1,
            "c2": c2,
            "light": is_light,
            "label": status_label,
        }
    )
    status_html = html.escape(status_label)

    if is_light:
        text_main = "#0f172a"
        text_sub = "rgba(30, 41, 59, 0.80)"
        title_grad = f"linear-gradient(100deg, #0f172a 8%, {c1} 52%, {c2} 100%)"
        hero_bg = (
            f"radial-gradient(620px 260px at 82% 50%, color-mix(in srgb, {c1} 18%, transparent), transparent 65%),"
            f"radial-gradient(460px 220px at 12% 10%, color-mix(in srgb, {c2} 16%, transparent), transparent 65%),"
            "linear-gradient(135deg, rgba(255, 255, 255, 0.96) 0%, rgba(241, 245, 252, 0.95) 55%, rgba(235, 241, 252, 0.98) 100%)"
        )
        hero_border = "rgba(100, 116, 139, 0.24)"
        hero_shadow = (
            "0 18px 40px rgba(15, 23, 42, 0.10), inset 0 1px 0 rgba(255, 255, 255, 0.9)"
        )
        grid_line = "rgba(71, 85, 105, 0.08)"
        pill_color = "#1e293b"
        status_bg = "rgba(255, 255, 255, 0.78)"
        chip_bg = "rgba(255, 255, 255, 0.76)"
        chip_border = "rgba(100, 116, 139, 0.24)"
        ctrl_bg = "rgba(255, 255, 255, 0.86)"
        ctrl_hover = "rgba(241, 245, 249, 0.98)"
    else:
        text_main = "#eef2ff"
        text_sub = "rgba(226, 232, 240, 0.82)"
        title_grad = f"linear-gradient(100deg, #ffffff 10%, {c2} 55%, {c1} 100%)"
        hero_bg = (
            f"radial-gradient(650px 260px at 82% 50%, color-mix(in srgb, {c1} 26%, transparent), transparent 65%),"
            f"radial-gradient(480px 240px at 14% 12%, color-mix(in srgb, {c2} 22%, transparent), transparent 65%),"
            "linear-gradient(135deg, rgba(11, 15, 28, 0.96) 0%, rgba(17, 24, 44, 0.94) 55%, rgba(10, 14, 26, 0.98) 100%)"
        )
        hero_border = "rgba(148, 163, 184, 0.22)"
        hero_shadow = (
            "0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.10)"
        )
        grid_line = "rgba(148, 163, 184, 0.06)"
        pill_color = "#e0f2fe"
        status_bg = "rgba(15, 23, 42, 0.55)"
        chip_bg = "rgba(255, 255, 255, 0.055)"
        chip_border = "rgba(255, 255, 255, 0.11)"
        ctrl_bg = "rgba(15, 23, 42, 0.72)"
        ctrl_hover = "rgba(30, 41, 59, 0.90)"

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="color-scheme" content="{scheme}" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: 100%;
    background: transparent;
    color: {text_main};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    overflow: hidden;
    color-scheme: {scheme};
  }}
  .hero {{
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 20px;
    border: 1px solid {hero_border};
    background: {hero_bg};
    box-shadow: {hero_shadow};
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(220px, 0.95fr);
    align-items: center;
    padding: 26px 34px;
    overflow: hidden;
  }}
  .grid-floor {{
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient({grid_line} 1px, transparent 1px),
      linear-gradient(90deg, {grid_line} 1px, transparent 1px);
    background-size: 38px 38px;
    mask-image: radial-gradient(ellipse at 70% 50%, rgba(0,0,0,0.9), transparent 78%);
    pointer-events: none;
  }}
  .left {{
    position: relative;
    z-index: 2;
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .eyebrow-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .team-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: {pill_color};
    background: linear-gradient(90deg, color-mix(in srgb, {c1} 22%, transparent), color-mix(in srgb, {c2} 18%, transparent));
    border: 1px solid color-mix(in srgb, {c1} 50%, rgba(148,163,184,0.25));
    box-shadow: 0 0 16px color-mix(in srgb, {c1} 18%, transparent);
  }}
  .pulse {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {c2};
    box-shadow: 0 0 10px {c2};
  }}
  .status-pill {{
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: {text_sub};
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid {chip_border};
    background: {status_bg};
  }}
  h1 {{
    font-size: clamp(34px, 4.4vw, 54px);
    line-height: 1.02;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: {title_grad};
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }}
  .tagline {{
    max-width: 540px;
    font-size: 14.5px;
    line-height: 1.48;
    color: {text_sub};
  }}
  .chips {{
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
    margin-top: 4px;
  }}
  .chip {{
    font-size: 11px;
    font-weight: 500;
    color: {text_main};
    padding: 4px 10px;
    border-radius: 9px;
    white-space: nowrap;
    background: {chip_bg};
    border: 1px solid {chip_border};
    backdrop-filter: blur(8px);
  }}
  .stage {{
    position: relative;
    width: 100%;
    height: 100%;
    min-height: 200px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  canvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }}
  canvas:active {{ cursor: grabbing; }}
  .ctrl {{
    position: absolute;
    right: 14px;
    bottom: 12px;
    z-index: 4;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: {text_main};
    background: {ctrl_bg};
    border: 1px solid {chip_border};
    cursor: pointer;
    transition: background-color 0.18s ease, border-color 0.18s ease;
  }}
  .ctrl:hover {{
    background: {ctrl_hover};
    border-color: {c2};
  }}
  .ctrl:focus-visible {{
    outline: 2px solid {c2};
    outline-offset: 2px;
  }}
  @media (max-width: 780px) {{
    .hero {{ grid-template-columns: 1fr; padding: 20px 22px; }}
    .stage {{ display: none; }}
    .tagline {{ font-size: 13.5px; }}
  }}
</style>
</head>
<body>
  <section class="hero" id="hero" aria-label="TruthLens by Team Gradient Debuggers">
    <div class="grid-floor"></div>
    <div class="left">
      <div class="eyebrow-row">
        <span class="team-pill"><span class="pulse"></span>Team Gradient Debuggers</span>
        <span class="status-pill">{status_html}</span>
      </div>
      <h1>TruthLens</h1>
      <p class="tagline">
        Real or AI? Explainable synthetic-video detection combining visual deep-learning
        embeddings with transparent confidence bands and reliability checks.
      </p>
      <div class="chips">
        <span class="chip">100% Offline Inference</span>
        <span class="chip">SHA-256 Verified Models</span>
        <span class="chip">Grouped-CV Validated</span>
        <span class="chip">Calibrated Uncertainty</span>
      </div>
    </div>
    <div class="stage">
      <canvas id="orb" aria-label="Interactive 3D neural lens visualization"></canvas>
    </div>
    <button type="button" class="ctrl" id="toggle">Pause</button>
  </section>
<script>
(() => {{
  const CFG = {cfg};
  const canvas = document.getElementById("orb");
  const ctx = canvas.getContext("2d");
  const hero = document.getElementById("hero");
  const toggleBtn = document.getElementById("toggle");

  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let running = !prefersReduced;
  toggleBtn.textContent = running ? "Pause" : "Play";

  let W = 0, H = 0, dpr = 1;
  function resize() {{
    const rect = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.max(1, rect.width);
    H = Math.max(1, rect.height);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }}
  resize();
  window.addEventListener("resize", resize);

  const N = 84;
  const pts = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N; i++) {{
    const y = 1 - (i / (N - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const th = golden * i;
    pts.push({{ x: Math.cos(th) * r, y, z: Math.sin(th) * r }});
  }}

  const edges = [];
  for (let i = 0; i < N; i++) {{
    for (let j = i + 1; j < N; j++) {{
      const dx = pts[i].x - pts[j].x;
      const dy = pts[i].y - pts[j].y;
      const dz = pts[i].z - pts[j].z;
      if (dx * dx + dy * dy + dz * dz < 0.23) edges.push([i, j]);
    }}
  }}

  const ringPts = Array.from({{ length: 48 }}, (_, k) => ({{
    a: (k / 48) * Math.PI * 2,
    rad: 1.32 + (k % 3) * 0.08,
    tilt: k % 2 === 0 ? 0.42 : -0.58,
  }}));

  let ax = 0.28, ay = 0.0, targetX = 0.28, targetY = 0.0;
  let dragging = false, lastPX = 0, lastPY = 0;

  hero.addEventListener("pointermove", (e) => {{
    const r = hero.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width - 0.5;
    const ny = (e.clientY - r.top) / r.height - 0.5;
    if (dragging) {{
      ay += (e.clientX - lastPX) * 0.008;
      ax += (e.clientY - lastPY) * 0.008;
      lastPX = e.clientX; lastPY = e.clientY;
    }} else {{
      targetX = 0.28 + ny * 0.55;
      targetY = nx * 0.65;
    }}
  }});
  canvas.addEventListener("pointerdown", (e) => {{
    dragging = true; lastPX = e.clientX; lastPY = e.clientY;
  }});
  window.addEventListener("pointerup", () => {{ dragging = false; }});

  toggleBtn.addEventListener("click", () => {{
    running = !running;
    toggleBtn.textContent = running ? "Pause" : "Play";
    if (running) requestAnimationFrame(draw);
  }});

  function rot(p, rx, ry) {{
    const cy = Math.cos(ry), sy = Math.sin(ry);
    const x1 = p.x * cy - p.z * sy;
    const z1 = p.x * sy + p.z * cy;
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const y2 = p.y * cx - z1 * sx;
    const z2 = p.y * sx + z1 * cx;
    return {{ x: x1, y: y2, z: z2 }};
  }}

  function proj(p, cx, cy, scale) {{
    const f = 3.2;
    const k = f / (f + p.z);
    return {{ x: cx + p.x * scale * k, y: cy + p.y * scale * k, z: p.z, k }};
  }}

  let t = 0;
  function draw() {{
    ctx.clearRect(0, 0, W, H);
    const cx = W * 0.52;
    const cy = H * 0.5;
    const scale = Math.min(W, H) * 0.34;

    if (running && !dragging) {{
      t += 0.012;
      ay += 0.008;
    }}
    ax += (targetX - ax) * 0.035;

    const aura = ctx.createRadialGradient(cx, cy, scale * 0.15, cx, cy, scale * 1.65);
    aura.addColorStop(0, CFG.c2 + (CFG.light ? "2e" : "44"));
    aura.addColorStop(0.45, CFG.c1 + (CFG.light ? "18" : "22"));
    aura.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(cx, cy, scale * 1.65, 0, Math.PI * 2);
    ctx.fill();

    const core = ctx.createRadialGradient(cx, cy, 2, cx, cy, scale * 0.42);
    core.addColorStop(0, CFG.light ? "#ffffff" : "#ffffffcc");
    core.addColorStop(0.35, CFG.c2 + (CFG.light ? "88" : "aa"));
    core.addColorStop(1, CFG.c1 + "00");
    ctx.fillStyle = core;
    ctx.beginPath();
    ctx.arc(cx, cy, scale * 0.42, 0, Math.PI * 2);
    ctx.fill();

    const p2d = pts.map((p) => proj(rot(p, ax, ay + targetY * 0.35), cx, cy, scale));

    ctx.lineWidth = CFG.light ? 1.0 : 0.85;
    for (const [i, j] of edges) {{
      const a = p2d[i], b = p2d[j];
      const depth = (a.z + b.z) * 0.5;
      const alpha = Math.max(CFG.light ? 0.10 : 0.06, Math.min(0.58, (CFG.light ? 0.40 : 0.34) - depth * 0.24));
      ctx.strokeStyle = depth < 0 ? CFG.c2 + Math.round(alpha * 255).toString(16).padStart(2, "0")
                                  : CFG.c1 + Math.round(alpha * 210).toString(16).padStart(2, "0");
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }}

    for (let rIdx = 0; rIdx < 2; rIdx++) {{
      const tilt = rIdx === 0 ? 0.52 : -0.62;
      const rad = rIdx === 0 ? 1.32 : 1.48;
      const spin = rIdx === 0 ? t * 0.7 : -t * 0.5;
      ctx.beginPath();
      for (let s = 0; s <= 72; s++) {{
        const a = (s / 72) * Math.PI * 2 + spin;
        const p3 = {{ x: Math.cos(a) * rad, y: Math.sin(a) * Math.sin(tilt) * rad * 0.55, z: Math.sin(a) * Math.cos(tilt) * rad }};
        const pp = proj(rot(p3, ax * 0.5, ay * 0.2), cx, cy, scale);
        if (s === 0) ctx.moveTo(pp.x, pp.y);
        else ctx.lineTo(pp.x, pp.y);
      }}
      ctx.strokeStyle = rIdx === 0 ? CFG.c2 + "77" : CFG.c1 + "66";
      ctx.lineWidth = rIdx === 0 ? 1.35 : 1.05;
      ctx.stroke();
    }}

    for (const rp of ringPts) {{
      const a = rp.a + (rp.tilt > 0 ? t * 0.65 : -t * 0.48);
      const p3 = {{ x: Math.cos(a) * rp.rad, y: Math.sin(a) * Math.sin(rp.tilt) * rp.rad * 0.55, z: Math.sin(a) * Math.cos(rp.tilt) * rp.rad }};
      const pp = proj(rot(p3, ax * 0.5, ay * 0.2), cx, cy, scale);
      const alpha = Math.max(0.20, Math.min(0.95, 0.64 - pp.z * 0.25));
      ctx.fillStyle = rp.tilt > 0 ? CFG.c2 : CFG.c1;
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      ctx.arc(pp.x, pp.y, Math.max(1.0, 2.1 * pp.k), 0, Math.PI * 2);
      ctx.fill();
    }}
    ctx.globalAlpha = 1;

    for (const p of p2d) {{
      const alpha = Math.max(0.22, Math.min(1, 0.72 - p.z * 0.36));
      const rad = Math.max(1.1, 2.6 * p.k);
      ctx.fillStyle = p.z < -0.15 ? (CFG.light ? "#0f172a" : "#eef2ff") : (p.z < 0.25 ? CFG.c2 : CFG.c1);
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
      ctx.fill();
    }}
    ctx.globalAlpha = 1;

    if (running) requestAnimationFrame(draw);
  }}
  draw();
}})();
</script>
</body>
</html>"""
    components.html(doc, height=height, scrolling=False)
