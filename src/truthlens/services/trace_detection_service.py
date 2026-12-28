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
from truthlens.cnnrnn.data import FRAMES, SECONDS, SIZE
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
    f"Only the first {SECONDS} seconds are examined, as {FRAMES} frames.",
    "Trained on short clips from a few video generators; newer ones may be missed.",
    "Heavy compression, filters or re-uploads can shift the score.",
    "It sees how a clip looks, not who made it or whether the content is true.",
]


def sampling_facts(info: dict[str, Any]) -> dict[str, Any]:
    """Which source frames were looked at, for the UI. Mirrors data.read_video."""
    duration = float(info.get("duration_s") or 0.0)
    fps = float(info.get("fps") or 0.0)
    total = int(info.get("n_frames") or 0)
    examined = min(duration, float(SECONDS))
    resampled = max(int(round(examined * 25)), 1)  # normalise() writes 25 fps
    picked = np.linspace(0, resampled - 1, FRAMES)
    return {
        "frames_total": total,
        "frames_sampled": FRAMES,
        "seconds_examined": SECONDS,
        "sampling_rate_hz": round(FRAMES / examined, 3) if examined else None,
        "every_nth_frame": max(int(round(examined * fps / FRAMES)), 1),
        "share_of_frames": round(FRAMES / total, 4) if total else 0.0,
        "timestamps_s": [round(int(i) / 25, 2) for i in picked],
    }


def _changed_copies(frames: FrameStack) -> list[tuple[str, FrameStack]]:
    """Mildly altered copies a sound verdict should survive."""
    edge = SIZE // 20
    crop = [cv2.resize(f[edge:-edge, edge:-edge], (SIZE, SIZE)) for f in frames]
    blur = [cv2.GaussianBlur(f, (3, 3), 0.8) for f in frames]
    jpeg = []
    for f in frames:
        _, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 60])
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        jpeg.append(f if decoded is None else decoded)
    return [
        ("crop", np.stack(crop)),
        ("blur", np.stack(blur)),
        ("recompression", np.stack(jpeg)),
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
        if shape != (FRAMES, SIZE, SIZE, 3):
            raise DecodeError("The video could not be processed.")
        raw = base64.b64decode(out["frames_b64"])
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        return frames, dict(out.get("video_info") or {})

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
        return [
            first,
            f"Frame {most + 1} counted most ({s.attention[most]:.0%} of the attention).",
            f"Other crops and the mirror image score {s.band[0]:.0%} to {s.band[1]:.0%}.",
            *warnings[:2],
        ]

    def _report(
        self,
        s: TraceScore,
        frames: FrameStack,
        info: dict[str, Any],
        stability: StabilityResult | None,
    ) -> JustificationReport:
        m = self._m.manifest
        auc = m["metrics"]["nested_auc"]
        verdict = verdict_for(s.p_fake, *self._thr)
        shown = sorted(int(i) for i in np.argsort(-s.attention)[:4])
        cams = heatmaps(self._m.model, frames, shown, toward_ai=s.p_fake >= 0.5)
        warnings = frame_shortcut_warnings(frames)
        if s.band[1] - s.band[0] > 0.4:
            warnings.append("Different crops disagree strongly; treat with caution.")
        checks = [
            (
                "Frames decoded",
                True,
                f"{len(frames)} frames from the first {SECONDS} s",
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
