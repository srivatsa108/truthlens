"""Detection with TraceNet: one scoring path for API and batch."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.confounds import frame_shortcut_warnings
from truthlens.cnn.frames import FrameStack
from truthlens.cnnrnn.artifact import LoadedTraceNet
from truthlens.cnnrnn.data import (
    FRAMES,
    LONG_WINDOWS,
    MAX_SECONDS,
    RATE,
    SECONDS,
    SIZE,
    STRIDE,
    WINDOWS,
)
from truthlens.cnnrnn.evaluate import Platt
from truthlens.cnnrnn.serve import TraceScore, heatmaps, score
from truthlens.config import AppConfig
from truthlens.domain.interfaces import AnalysisBackend
from truthlens.domain.models import Verdict
from truthlens.errors import DecodeError
from truthlens.explain.justification import (
    DISCLAIMER,
    FrameItem,
    JustificationReport,
    ModelLevel,
    Reliability,
    StabilityResult,
    render_html,
)
from truthlens.services.detection_service import verdict_for

LIMITATIONS = [
    f"Only short samples are examined: up to {WINDOWS} windows of {SECONDS} seconds, "
    f"or {LONG_WINDOWS} for videos over {MAX_SECONDS} s. A short edit can be missed.",
    "Trained on short clips from a few video generators; newer ones may be missed.",
    "Heavy compression, filters or re-uploads can shift the score.",
    "It sees how a clip looks, not who made it or whether the content is true.",
]


def frame_times(starts: list[float]) -> list[float]:
    """When each sampled frame occurs, window after window."""
    return [round(s + i * STRIDE / RATE, 2) for s in starts for i in range(FRAMES)]


def pick_frames(
    window_probs: NDArray[np.float64],
    attention: NDArray[np.float64],
    times: list[float],
    toward_ai: bool,
    count: int = 4,
) -> list[tuple[int, int]]:
    """(window, frame) pairs from the windows leaning hardest toward the answer.

    One frame from each window first, in the order the model weighted them.
    """
    order = np.argsort(-window_probs if toward_ai else window_probs, kind="stable")
    ranked = [np.argsort(-attention[w], kind="stable") for w in order]
    picked: dict[float, tuple[int, int]] = {}
    for rank in range(attention.shape[1]):
        for w, frames in zip(order, ranked, strict=True):
            pair = (int(w), int(frames[rank]))
            if len(picked) < count:
                picked.setdefault(times[pair[0] * FRAMES + pair[1]], pair)
    return [picked[t] for t in sorted(picked)]


def _clock(seconds: float) -> str:
    tenths = int(seconds * 10 + 1e-6)  # cut, not rounded: app.js does the same
    return f"{tenths // 600}:{tenths % 600 / 10:04.1f}"


def suspicious_ranges(
    window_probs: NDArray[np.float64],
    starts: list[float],
    high: float,
    duration: float,
) -> list[dict[str, float]]:
    """Stretches of the video whose sampled parts are over the AI line."""
    out: list[dict[str, float]] = []
    for start, p in sorted(zip(starts, window_probs.tolist(), strict=True)):
        if p <= high:
            continue
        end = start + SECONDS
        if duration > 0:
            end = min(end, duration)
        if out and start <= out[-1]["end_s"]:
            out[-1]["end_s"] = max(out[-1]["end_s"], round(end, 2))
            out[-1]["p_fake"] = max(out[-1]["p_fake"], round(p, 4))
        else:
            out.append(
                {
                    "start_s": round(start, 2),
                    "end_s": round(end, 2),
                    "p_fake": round(p, 4),
                }
            )
    return out


def _listed(parts: list[dict[str, float]]) -> str:
    return ", ".join(
        f"{_clock(r['start_s'])} to {_clock(r['end_s'])} ({r['p_fake']:.0%})"
        for r in parts
    )


def hidden_parts_note(verdict: Verdict, parts: list[dict[str, float]]) -> str | None:
    """A warning for when some part looks AI-made and the whole video was not called AI."""
    if not parts or verdict is Verdict.LIKELY_AI:
        return None
    return (
        "Parts of this video look AI-made although the average does not: "
        f"{_listed(parts)}."
    )


def sampling_facts(info: dict[str, Any]) -> dict[str, Any]:
    """Which source frames were looked at, for the UI. Mirrors data.read_windows."""
    duration = float(info.get("duration_s") or 0.0)
    fps = float(info.get("fps") or 0.0)
    total = int(info.get("n_frames") or 0)
    starts = [float(v) for v in info.get("window_starts") or [0.0]]
    step = STRIDE / RATE
    times = sorted(
        {
            round(s + i * step, 2)
            for s in starts
            for i in range(FRAMES)
            if s + i * step < max(duration, step)
        }
    )
    examined = min(duration, len(starts) * FRAMES * step)
    return {
        "frames_total": total,
        "frames_sampled": len(times),
        "windows": len(starts),
        "seconds_examined": round(examined, 1),
        "sampling_rate_hz": round(1 / step, 3),
        "every_nth_frame": max(int(round(fps * step)), 1),
        "share_of_frames": round(min(len(times) / total, 1.0), 4) if total else 0.0,
        "timestamps_s": times,
    }


def _changed_copies(windows: FrameStack) -> list[tuple[str, FrameStack]]:
    """Mildly altered copies a sound verdict should survive."""
    edge = SIZE // 20

    def jpeg(f: FrameStack) -> FrameStack:
        _, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 60])
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return f if decoded is None else np.asarray(decoded, dtype=np.uint8)

    changes = {
        "crop": lambda f: cv2.resize(f[edge:-edge, edge:-edge], (SIZE, SIZE)),
        "blur": lambda f: cv2.GaussianBlur(f, (3, 3), 0.8),
        "recompression": jpeg,
    }
    return [
        (name, np.stack([np.stack([change(f) for f in w]) for w in windows]))
        for name, change in changes.items()
    ]


class TraceDetectionService:
    def __init__(
        self, cfg: AppConfig, backend: AnalysisBackend, loaded: LoadedTraceNet
    ) -> None:
        self._cfg, self._backend, self._m = cfg, backend, loaded
        t = loaded.manifest["thresholds"]
        self._thr = (float(t["low"]), float(t["high"]))
        self._platt = Platt(*loaded.manifest["platt"])

    @property
    def version(self) -> str:
        return self._m.version

    def _decode(self, path: Path) -> tuple[FrameStack, dict[str, Any]]:
        out = self._backend.analyze(path, "tracenet_frames")
        shape = tuple(int(v) for v in out["shape"])
        if len(shape) != 5 or shape[1:] != (FRAMES, SIZE, SIZE, 3) or not shape[0]:
            raise DecodeError("The video could not be processed.")
        raw = base64.b64decode(out["frames_b64"])
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        info = dict(out.get("video_info") or {})
        info["window_starts"] = [float(v) for v in out["starts"]]
        return frames, info

    def score_video(self, path: Path) -> float:
        """Calibrated p_fake. Used by the batch job."""
        return score(self._m.model, self._platt, self._decode(path)[0]).p_fake

    @staticmethod
    def _thumb(frame: FrameStack) -> str:
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
        return base64.b64encode(buf.tobytes()).decode() if ok else ""

    def analyze(self, path: Path, with_stability: bool = False) -> dict[str, Any]:
        frames, info = self._decode(path)
        s = score(self._m.model, self._platt, frames)
        stability = self._stability(frames, s.p_fake) if with_stability else None
        report = self._report(s, frames, info, stability)
        return {
            "p_fake": report.p_fake,
            "verdict": report.verdict,
            "confidence_band": [report.band_low, report.band_high],
            "justification": report.model_dump(),
            "report_html": render_html(report),
        }

    def analyze_image(self, path: Path, with_stability: bool = False) -> dict[str, Any]:
        """Score a still image with TraceNet (appearance + noise; no motion cues)."""
        out = self._backend.analyze(path, "tracenet_image")
        raw = base64.b64decode(out["frame_b64"])
        still = np.frombuffer(raw, dtype=np.uint8).reshape(SIZE, SIZE, 3)
        frames = np.repeat(still[None, None, ...], FRAMES, axis=1)
        info: dict[str, Any] = {
            "width": int(out["width"]),
            "height": int(out["height"]),
            "codec": path.suffix.lower().lstrip("."),
        }
        s = score(self._m.model, self._platt, frames)
        stability = self._stability(frames, s.p_fake) if with_stability else None
        report = self._report(s, frames, info, stability)
        # One picture repeated has no timeline, parts or motion to describe.
        report.frames = report.frames[:1]
        report.frame_scores, report.frame_times, report.sampling = [], [], {}
        report.counterfactual = ""
        report.suspicious = []
        report.reasoning = [
            report.reasoning[0],
            "One still picture was scored.",
        ]
        if report.frames:
            report.frames[0].reason = "Still image analysed (no motion cues)"
        report.reliability.quality_warnings.insert(
            0,
            "This is a still image. TruthLens was trained on video clips, so motion "
            "cues are absent and this score is less reliable than for video.",
        )
        return {
            "media_type": "image",
            "p_fake": report.p_fake,
            "verdict": report.verdict,
            "confidence_band": [report.band_low, report.band_high],
            "justification": report.model_dump(),
            "report_html": render_html(report),
        }

    def _stability(self, frames: FrameStack, base: float) -> StabilityResult:
        v0 = verdict_for(base, *self._thr)
        variants: list[dict[str, Any]] = []
        for name, copy in _changed_copies(frames):
            p = score(self._m.model, self._platt, copy).p_fake
            verdict = verdict_for(p, *self._thr).value
            variants.append({"name": name, "p_fake": p, "verdict": verdict})
        stable = all(v["verdict"] == v0.value for v in variants)
        note = (
            "The verdict held under mild crop, blur and recompression."
            if stable
            else "The verdict flipped under a mild change: treat it as unstable."
        )
        return StabilityResult(stable=stable, variants=variants, note=note)

    def _reasoning(
        self,
        s: TraceScore,
        verdict: Verdict,
        warnings: list[str],
        starts: list[float],
    ) -> list[str]:
        low, high = self._thr
        if verdict is Verdict.UNCERTAIN:
            first = (
                f"Called uncertain because the score ({s.p_fake:.0%}) is between "
                f"{low:.0%} and {high:.0%}."
            )
        else:
            line = high if verdict is Verdict.LIKELY_AI else low
            first = (
                f"Called {verdict.value} because the score ({s.p_fake:.0%}) is past "
                f"the {line:.0%} line."
            )
        toward_ai = s.p_fake >= 0.5
        top = int(np.argmax(s.window_probs) if toward_ai else np.argmin(s.window_probs))
        parts = ", ".join(f"{p:.0%}" for p in s.window_probs)
        return [
            first,
            f"{len(s.window_probs)} parts of the video were scored: {parts}."
            if len(s.window_probs) > 1
            else "The video is short, so one 2 second window was scored.",
            f"The part starting at {_clock(starts[top])} leaned most toward "
            f"{'AI' if toward_ai else 'real'}.",
            f"Other crops and the mirror image score {s.band[0]:.0%} to {s.band[1]:.0%}.",
            *warnings[:2],
        ]

    def _report(
        self,
        s: TraceScore,
        windows: FrameStack,
        info: dict[str, Any],
        stability: StabilityResult | None,
    ) -> JustificationReport:
        m = self._m.manifest
        auc = m["metrics"]["nested_auc"]
        verdict = verdict_for(s.p_fake, *self._thr)
        starts = [float(v) for v in info.get("window_starts") or [0.0]]
        times = frame_times(starts)
        toward_ai = s.p_fake >= 0.5
        shown = pick_frames(s.window_probs, s.attention, times, toward_ai)
        cams = {
            w: heatmaps(
                self._m.model,
                windows[w],
                [t for v, t in shown if v == w],
                toward_ai=toward_ai,
            )
            for w in {w for w, _ in shown}
        }
        warnings = frame_shortcut_warnings(windows[0])
        parts = suspicious_ranges(
            s.window_probs,
            starts,
            self._thr[1],
            float(info.get("duration_s") or 0.0),
        )
        hidden = hidden_parts_note(verdict, parts)
        if hidden:
            warnings.insert(0, hidden)
        if s.window_probs.max() - s.window_probs.min() > 0.5:
            warnings.append("Parts of the video score very differently.")
        if s.band[1] - s.band[0] > 0.4:
            warnings.append("Different crops disagree strongly; treat with caution.")
        checks = [
            (
                "Frames decoded",
                True,
                f"{len(windows)} window(s) of {FRAMES} frames",
            ),
            (
                "Model file verified (SHA-256)",
                True,
                str(m.get("model_sha256", ""))[:12],
            ),
            (
                "Crops and mirror image agree",
                s.band[1] - s.band[0] <= 0.4,
                f"{s.band[0]:.0%} to {s.band[1]:.0%}",
            ),
        ]
        return JustificationReport(
            p_fake=s.p_fake,
            verdict=verdict.value,
            band_low=s.band[0],
            band_high=s.band[1],
            band_note=(
                "Range of the score over other crops and the mirror image. It shows "
                "consistency, not the model's full uncertainty."
            ),
            evidence_for=[],
            counter_evidence=[],
            counterfactual=(
                "The running score through each sampled part is shown in the chart."
            ),
            reliability=Reliability(
                novelty_score=0.0,
                outside_training=False,
                novelty_note=(
                    "This model does not check whether a clip is unlike its training "
                    "videos."
                ),
                quality_warnings=warnings,
                calibration_statement=(
                    "Calibrated on held-back videos from the training collection. It "
                    "is less reliable on videos from elsewhere."
                ),
                stability=stability,
            ),
            model_level=ModelLevel(
                model_name=str(m["model_name"]),
                version=self._m.version,
                cv_auc=float(auc["point"]),
                cv_auc_ci=[float(auc["ci95"][0]), float(auc["ci95"][1])],
                reason=(
                    "TraceNet, built and trained for this project from random "
                    "weights: one encoder reads each frame, a second reads its noise "
                    "residual, a GRU follows how they change over time and attention "
                    "weighs the moments."
                ),
                limitations=LIMITATIONS,
            ),
            frames=[
                FrameItem(
                    index=w * FRAMES + t,
                    time_s=times[w * FRAMES + t],
                    reason=f"At {_clock(times[w * FRAMES + t])}, in a part scoring "
                    f"{s.window_probs[w]:.0%} AI",
                    thumb=self._thumb(windows[w][t]),
                    cam_thumb=self._thumb(cams[w][t]),
                )
                for w, t in shown
            ],
            frame_scores=[float(v) for v in s.frame_probs.ravel()],
            frame_times=times,
            video_info=info,
            sampling=sampling_facts(info),
            verification=[{"check": c, "ok": ok, "detail": d} for c, ok, d in checks],
            reasoning=self._reasoning(s, verdict, warnings, starts)
            + ([f"Parts over the AI line: {_listed(parts)}."] if parts else []),
            suspicious=parts,
            contributions={},
            disclaimer=DISCLAIMER,
        )
