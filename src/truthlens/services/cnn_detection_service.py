"""Detection with the CNN-embedding model: one scoring path for API and batch."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from truthlens.cnn.artifact import LoadedCnn
from truthlens.cnn.crops import Crops
from truthlens.cnn.detector import CnnScore, CnnScorer
from truthlens.cnn.frames import CNN_FRAMES, CNN_SIZE, FrameStack
from truthlens.cnn.gradcam import frame_shortcut_warnings, has_format_confound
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

    def _multiscale(self, path: Path) -> tuple[FrameStack, Crops]:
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
        return frames, crops

    def score_video(self, path: Path) -> float:
        """Calibrated, clipped p_fake. Used by the batch job."""
        if self._is_multiscale():
            frames, crops = self._multiscale(path)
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
            frames, crops = self._multiscale(path)
            s = self._scorer.score_multiscale(frames, crops)
        else:
            frames = self._frames(path)
            s = self._scorer.score(frames)
        report = self._report(s, frames)
        return {
            "p_fake": report.p_fake,
            "verdict": report.verdict,
            "confidence_band": [report.band_low, report.band_high],
            "justification": report.model_dump(),
            "report_html": render_html(report),
        }

    def _verdict(self, s: CnnScore, frames: FrameStack) -> Verdict:
        """A clip unlike the training videos never gets a confident verdict.

        A dark and/or captioned clip looks like the AI reels in the training data, so a
        "likely AI" verdict on it is held back as uncertain (the probability is unchanged).
        """
        if s.outside_training:
            return Verdict.UNCERTAIN
        v = verdict_for(s.p_fake, *self._thr)
        if v is Verdict.LIKELY_AI and has_format_confound(frames):
            return Verdict.UNCERTAIN
        return v

    def _report(self, s: CnnScore, frames: FrameStack) -> JustificationReport:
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
                "This clip has a dark background and/or burned-in captions, like the AI "
                "reels in the training data. The probability is shown, but the verdict is "
                "held at uncertain because format alone can raise the AI score."
            )
        if spread > 0.4:
            warnings.append(
                "The sampled frames disagree strongly; treat the verdict with caution."
            )
        return JustificationReport(
            p_fake=s.p_fake,
            verdict=self._verdict(s, frames).value,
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
            disclaimer=DISCLAIMER,
        )
