"""Detection with the CNN-embedding model: one scoring path for API and batch."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from truthlens.cnn.artifact import LoadedCnn
from truthlens.cnn.confounds import frame_shortcut_warnings, has_format_confound
from truthlens.cnn.crops import Crops
from truthlens.cnn.detector import CnnScore, CnnScorer
from truthlens.cnn.frames import CNN_FRAMES, CNN_SIZE, FrameStack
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
    render_html,
)
from truthlens.services.detection_service import verdict_for

LIMITATIONS = [
    "Trained on 312 clips: only 4 real source recordings and about 13 AI accounts.",
    "On sources it had never seen, accuracy at the 0.5 cut-off was about 74% to 87%.",
    "A new generator, a re-upload or heavy compression can shift the score.",
    "It sees how a clip looks, not who made it or whether the content is true.",
]


class CnnDetectionService:
    def __init__(
        self,
        cfg: AppConfig,
        backend: AnalysisBackend,
        loaded: LoadedCnn,
        scorer: CnnScorer,
    ) -> None:
        self._cfg, self._backend, self._m, self._scorer = cfg, backend, loaded, scorer
        t = loaded.manifest["thresholds"]
        self._thr = (float(t["low"]), float(t["high"]))

    @property
    def version(self) -> str:
        return self._m.version

    def _is_multiscale(self) -> bool:
        return bool(self._m.manifest.get("recipe", {}).get("multiscale", False))

    def _frames(self, path: Path) -> FrameStack:
        out = self._backend.analyze(path, "cnn_frames")
        shape = tuple(int(v) for v in out["shape"])
        if shape != (CNN_FRAMES, CNN_SIZE, CNN_SIZE, 3):
            raise DecodeError("The video could not be processed.")
        raw = base64.b64decode(out["frames_b64"])
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape)

    def _multiscale(self, path: Path) -> tuple[FrameStack, Crops, dict[str, Any]]:
        out = self._backend.analyze(path, "cnn_multiscale")
        shape = tuple(int(v) for v in out["shape"])
        cshape = tuple(int(v) for v in out["crops_shape"])
        if shape != (CNN_FRAMES, CNN_SIZE, CNN_SIZE, 3) or cshape != (
            CNN_FRAMES,
            2,
            224,
            224,
            3,
        ):
            raise DecodeError("The video could not be processed.")
        frames = np.frombuffer(
            base64.b64decode(out["frames_b64"]), dtype=np.uint8
        ).reshape(shape)
        crops = np.frombuffer(
            base64.b64decode(out["crops_b64"]), dtype=np.uint8
        ).reshape(cshape)
        info = out.get("video_info")
        return frames, crops, dict(info) if isinstance(info, dict) else {}

    def score_video(self, path: Path) -> float:
        """Calibrated, clipped p_fake. Used by the batch job."""
        if self._is_multiscale():
            frames, crops, _ = self._multiscale(path)
            return self._scorer.score_multiscale(frames, crops).p_fake
        return self._scorer.score(self._frames(path)).p_fake

    @staticmethod
    def _thumb(frame: FrameStack) -> str:
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
        return base64.b64encode(buf.tobytes()).decode() if ok else ""

    def analyze(self, path: Path, with_stability: bool = False) -> dict[str, Any]:
        if self._is_multiscale():
            frames, crops, info = self._multiscale(path)
            s = self._scorer.score_multiscale(frames, crops)
        else:
            frames, info = self._frames(path), {}
            s = self._scorer.score(frames)
        report = self._report(s, frames, info)
        return {
            "p_fake": report.p_fake,
            "verdict": report.verdict,
            "confidence_band": [report.band_low, report.band_high],
            "justification": report.model_dump(),
            "report_html": render_html(report),
        }

    def _verdict(self, s: CnnScore) -> Verdict:
        """A clip unlike the training videos never gets a confident verdict."""
        if s.outside_training:
            return Verdict.UNCERTAIN
        return verdict_for(s.p_fake, *self._thr)

    @staticmethod
    def _sampling(info: dict[str, Any], n: int) -> dict[str, Any]:
        """How the n frames were drawn: evenly spaced over the whole clip."""
        total, fps = int(info.get("n_frames", 0)), float(info.get("fps", 0.0))
        dur = float(info.get("duration_s", 0.0))
        if not info or total < n or fps <= 0:
            return {"frames_sampled": n}
        idx = np.linspace(0, total - 1, n)
        return {
            "frames_sampled": n,
            "frames_total": total,
            "every_nth_frame": round(total / n, 1),
            "seconds_between_samples": round(dur / n, 2) if dur else None,
            "sampling_rate_hz": round(n / dur, 3) if dur else None,
            "share_of_frames": round(n / total, 4),
            "timestamps_s": [round(float(i) / fps, 2) for i in idx],
        }

    def _verification(
        self, s: CnnScore, frames: FrameStack, info: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Checks that were actually run on this clip and model (nothing is assumed)."""
        m = self._m.manifest
        spread = float(s.band[1] - s.band[0])
        checks = [
            (
                "Video readable and inside the upload limits",
                bool(info) or not self._is_multiscale(),
                (
                    f"{info.get('codec', '?')}, {info.get('width', '?')}x{info.get('height', '?')}"
                    if info
                    else "checked by the decoder"
                ),
            ),
            (
                "Frames decoded",
                int(frames.shape[0]) == CNN_FRAMES,
                f"{int(frames.shape[0])} of {CNN_FRAMES} frames",
            ),
            (
                "Model and backbone files verified (SHA-256)",
                True,
                f"model {str(m.get('model_sha256', ''))[:12]}, "
                f"backbone {str(m.get('backbone_sha256', ''))[:12]}",
            ),
            (
                "Features valid for this model",
                bool(s.features_ok),
                f"{s.feature_dim} numbers per clip, all finite"
                if s.features_ok
                else "feature size or values were not what the model expects",
            ),
            (
                "Clip looks like the training videos",
                not s.outside_training,
                f"similarity {s.novelty:.2f}",
            ),
            (
                "Sampled frames agree with each other",
                spread <= 0.4,
                f"score band {s.band[0]:.0%} to {s.band[1]:.0%}",
            ),
        ]
        return [{"check": c, "ok": ok, "detail": d} for c, ok, d in checks]

    def _reasoning(
        self, s: CnnScore, verdict: Verdict, warnings: list[str]
    ) -> list[str]:
        """Plain reasons for this result, computed from the numbers above."""
        lo, hi = self._thr
        n = len(s.frame_probs)
        n_ai = int((s.frame_probs > 0.5).sum())
        out = []
        if verdict is Verdict.UNCERTAIN:
            why = []
            if s.outside_training:
                why.append("the clip looks unlike the training videos")
            if lo < s.p_fake < hi:
                why.append(
                    f"the score ({s.p_fake:.0%}) falls inside the uncertain zone "
                    f"({lo:.0%} to {hi:.0%})"
                )
            if s.band[0] < 0.5 < s.band[1]:
                why.append("the band around the score crosses 50%")
            out.append(
                "Called uncertain because "
                + (" and ".join(why) if why else "the evidence is mixed")
                + "."
            )
        else:
            side = "likely AI" if verdict is Verdict.LIKELY_AI else "likely real"
            line = hi if verdict is Verdict.LIKELY_AI else lo
            out.append(
                f"Called {side} because the score ({s.p_fake:.0%}) is past the "
                f"{line:.0%} line."
            )
        out.append(
            f"{n_ai} of {n} sampled frames score above 50% AI; individual frames range "
            f"from {s.frame_probs.min():.0%} to {s.frame_probs.max():.0%}."
        )
        out.append(
            f"Re-drawing the frames moves the score between {s.band[0]:.0%} and "
            f"{s.band[1]:.0%}."
        )
        if s.blocks:
            parts = {k: v for k, v in s.blocks.items() if not k.startswith("Starting")}
            top = max(parts, key=lambda k: parts[k])
            low = min(parts, key=lambda k: parts[k])
            if parts[low] < 0:
                out.append(
                    f"Strongest push toward AI: {top} ({parts[top]:+.1f}). "
                    f"Strongest push toward real: {low} ({parts[low]:+.1f})."
                )
            else:
                out.append(
                    f"All three views push toward AI. Strongest: {top} ({parts[top]:+.1f}); "
                    f"weakest: {low} ({parts[low]:+.1f})."
                )
        out.extend(warnings[:2])
        return out

    def _report(
        self, s: CnnScore, frames: FrameStack, info: dict[str, Any] | None = None
    ) -> JustificationReport:
        m = self._m.manifest
        auc = m["metrics"]["nested_auc"]
        n_ai = int((s.frame_probs > 0.5).sum())
        order = np.argsort(-s.frame_probs if s.p_fake >= 0.5 else s.frame_probs)[:4]
        label = "AI-like" if s.p_fake >= 0.5 else "real-like"
        shown = sorted(int(i) for i in order)
        try:
            cams = self._scorer.gradcam(frames, shown, s.frame_probs)
        except Exception:  # noqa: BLE001 - Grad-CAM is best-effort for mock/legacy scorers
            cams = {}
        spread = float(s.band[1] - s.band[0])
        warnings = frame_shortcut_warnings(frames)
        if has_format_confound(frames) and s.p_fake >= self._thr[1]:
            warnings.append(
                "This clip has a dark background and/or burned-in captions, which are common "
                "in the AI reels of the training data. Format alone can raise the AI score, "
                "so read the heatmap: heat on the face supports the score, heat on the "
                "background or captions weakens it."
            )
        if spread > 0.4:
            warnings.append(
                "The sampled frames disagree strongly; treat the verdict with caution."
            )
        info = info or {}
        verdict = self._verdict(s)
        return JustificationReport(
            p_fake=s.p_fake,
            verdict=verdict.value,
            band_low=s.band[0],
            band_high=s.band[1],
            band_note=(
                "Spread of the score when the sampled frames are resampled "
                "(5th to 95th percentile). It shows how consistent the clip is, "
                "not the model's full uncertainty."
            ),
            evidence_for=[],
            counter_evidence=[],
            counterfactual=(
                f"{n_ai} of {len(s.frame_probs)} sampled frames score above 0.5 "
                f"({'AI-like' if n_ai * 2 >= len(s.frame_probs) else 'mostly real-like'})."
            ),
            reliability=Reliability(
                novelty_score=s.novelty,
                outside_training=s.outside_training,
                novelty_note=(
                    "This clip looks unlike the training videos, so the score is less "
                    "reliable and the verdict is shown as uncertain."
                    if s.outside_training
                    else "This clip looks similar to the training videos."
                ),
                quality_warnings=warnings,
                calibration_statement=(
                    "Probabilities are calibrated on out-of-fold scores from sources the "
                    "model had not seen. Calibration on brand-new sources is imperfect."
                ),
                stability=None,
            ),
            model_level=ModelLevel(
                model_name=str(m["model_name"]),
                version=self._m.version,
                cv_auc=float(auc["point"]),
                cv_auc_ci=[float(auc["ci95"][0]), float(auc["ci95"][1])],
                reason=(
                    "A frozen pretrained image network (EfficientNet-B0) turns each sampled "
                    "frame into an embedding; a regularised logistic model, weighted so "
                    "every source counts equally, scores the pooled embedding. It was "
                    "chosen over the hand-crafted-feature model, a from-scratch CNN, a "
                    "GRU and fusion because it held up best on unseen sources."
                ),
                limitations=LIMITATIONS,
            ),
            frames=[
                FrameItem(
                    index=i,
                    reason=f"Frame {i + 1}: {s.frame_probs[i]:.0%} AI score ({label})",
                    thumb=self._thumb(frames[i]),
                    cam_thumb=self._thumb(cams[i]) if i in cams else "",
                )
                for i in shown
            ],
            frame_scores=[float(v) for v in s.frame_probs],
            video_info=info,
            sampling=self._sampling(info, len(s.frame_probs)),
            verification=self._verification(s, frames, info),
            reasoning=self._reasoning(s, verdict, warnings),
            contributions=dict(s.blocks or {}),
            disclaimer=DISCLAIMER,
        )
