"""Detection with TraceNet: one scoring path for API and batch."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from truthlens.cnn.confounds import frame_shortcut_warnings
from truthlens.cnn.frames import FrameStack
from truthlens.cnnrnn.artifact import LoadedTraceNet
from truthlens.cnnrnn.data import FRAMES, RATE, SECONDS, SIZE, STRIDE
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
    f"At most three {SECONDS} second windows of the first 30 s are examined.",
    "Trained on short clips from a few video generators; newer ones may be missed.",
    "Heavy compression, filters or re-uploads can shift the score.",
    "It sees how a clip looks, not who made it or whether the content is true.",
]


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
        self, s: TraceScore, verdict: Verdict, warnings: list[str]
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
        most = int(np.argmax(s.attention))
        parts = ", ".join(f"{p:.0%}" for p in s.window_probs)
        return [
            first,
            f"{len(s.window_probs)} parts of the video were scored: {parts}."
            if len(s.window_probs) > 1
            else "The video is short, so one 2 second window was scored.",
            f"In the first window, frame {most + 1} counted most "
            f"({s.attention[most]:.0%} of the attention).",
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
        frames = windows[0]
        shown = sorted(int(i) for i in np.argsort(-s.attention)[:4])
        cams = heatmaps(self._m.model, frames, shown, toward_ai=s.p_fake >= 0.5)
        warnings = frame_shortcut_warnings(frames)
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
                "The score after each frame is shown in the timeline below."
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
                    index=i,
                    reason=f"Frame {i + 1}: {s.attention[i]:.0%} of the attention",
                    thumb=self._thumb(frames[i]),
                    cam_thumb=self._thumb(cams[i]),
                )
                for i in shown
            ],
            frame_scores=[float(v) for v in s.frame_probs],
            video_info=info,
            sampling=sampling_facts(info),
            verification=[{"check": c, "ok": ok, "detail": d} for c, ok, d in checks],
            reasoning=self._reasoning(s, verdict, warnings),
            contributions={},
            disclaimer=DISCLAIMER,
        )
