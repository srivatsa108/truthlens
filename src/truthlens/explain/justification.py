"""Five-layer Justification Report, assembled by small single-purpose collaborators."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from truthlens.domain.models import Verdict
from truthlens.explain.evidence_text import evidence_sentence, phrase
from truthlens.explain.frame_picker import pick_frames
from truthlens.explain.shap_explainer import ShapExplainer
from truthlens.modeling.store import ModelBundle

DISCLAIMER = (
    "This is an estimate, not proof. It is a probability from patterns learned on a small "
    "dataset, and new generators, re-uploads or heavy compression can change the signal."
)
LIMITATIONS = [
    "Small training set and possible source bias.",
    "Generators not seen in training can fool the model.",
    "Compression and re-upload change the signal.",
    "A probability is not proof.",
]


class EvidenceItem(BaseModel):
    feature: str
    label: str
    sentence: str
    value: float
    shap: float
    percentile_real: float
    percentile_fake: float
    towards: str


class FrameItem(BaseModel):
    index: int
    reason: str
    thumb: str
    cam_thumb: str = ""
    time_s: float = 0.0


class StabilityResult(BaseModel):
    stable: bool
    variants: list[dict[str, Any]]
    note: str


class Reliability(BaseModel):
    novelty_score: float
    outside_training: bool
    novelty_note: str
    quality_warnings: list[str]
    calibration_statement: str
    stability: StabilityResult | None = None


class ModelLevel(BaseModel):
    model_name: str
    version: str
    cv_auc: float
    cv_auc_ci: list[float]
    reason: str
    limitations: list[str]
    doc: str = "MODEL_SELECTION.md"


class JustificationReport(BaseModel):
    p_fake: float
    verdict: str
    band_low: float
    band_high: float
    band_note: str
    evidence_for: list[EvidenceItem]
    counter_evidence: list[EvidenceItem]
    counterfactual: str
    reliability: Reliability
    model_level: ModelLevel
    frames: list[FrameItem]
    frame_scores: list[float] = []  # per-frame AI score timeline (CNN model)
    frame_times: list[float] = []  # seconds into the video, matching frame_scores
    suspicious: list[dict[str, float]] = []  # start_s, end_s, p_fake over the AI line
    video_info: dict[str, Any] = {}  # container facts: fps, duration, size, codec
    sampling: dict[str, Any] = {}  # how the frames were sampled
    verification: list[dict[str, Any]] = []  # checks run on this clip: name, ok, detail
    reasoning: list[str] = []  # plain-language reasons for this result
    contributions: dict[str, float] = {}  # signed push toward AI per input block
    disclaimer: str = DISCLAIMER


def percentile_of(column: NDArray[np.float64], value: float) -> float:
    """Share of the training values at or below `value`, 0 to 100."""
    return float((column <= value).mean() * 100) if column.size else 50.0


class PercentileComparer:
    def __init__(self, bundle: ModelBundle) -> None:
        self._x, self._y = bundle.train_x, bundle.train_y

    def compare(self, j: int, value: float) -> tuple[float, float]:
        return (
            percentile_of(self._x[self._y == 0, j], value),
            percentile_of(self._x[self._y == 1, j], value),
        )


class EvidenceSelector:
    def __init__(self, bundle: ModelBundle, comparer: PercentileComparer) -> None:
        self._b, self._cmp = bundle, comparer

    def select(
        self, x: NDArray[np.float64], contrib: NDArray[np.float64], verdict_ai: bool
    ) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
        order = np.argsort(-np.abs(contrib))
        pro: list[EvidenceItem] = []
        con: list[EvidenceItem] = []
        for j in order:
            c = float(contrib[j])
            if abs(c) < 1e-12:
                continue
            toward_ai = c > 0
            pr, pf = self._cmp.compare(int(j), float(x[j]))
            name = self._b.features[int(j)]
            item = EvidenceItem(
                feature=name,
                label=phrase(name)[0],
                sentence=evidence_sentence(
                    name, float(x[j]), pr, pf, "AI" if toward_ai else "real"
                ),
                value=float(x[j]),
                shap=c,
                percentile_real=pr,
                percentile_fake=pf,
                towards="AI" if toward_ai else "real",
            )
            (pro if toward_ai == verdict_ai else con).append(item)
        return pro[:5], con[:3]


class NoveltyChecker:
    def __init__(self, bundle: ModelBundle) -> None:
        self._b = bundle

    def check(self, x: NDArray[np.float64]) -> tuple[float, bool, str]:
        score = float(self._b.novelty.decision_function(x.reshape(1, -1))[0])
        outside = score < self._b.novelty_cut
        note = (
            "This video looks unlike most training videos. Outside what this model has seen; "
            "treat the result as unreliable."
            if outside
            else "This video looks similar to the training videos."
        )
        return score, outside, note


class QualityChecker:
    def check(self, meta: dict[str, Any], features: dict[str, float]) -> list[str]:
        warn: list[str] = []
        if meta.get("duration_s", 99) < 2:
            warn.append("Very short clip: less evidence to judge.")
        if min(meta.get("width", 9999), meta.get("height", 9999)) < 360:
            warn.append("Low resolution: fine detail cues are weak.")
        if 0 < meta.get("bitrate", 1e9) < 300_000:
            warn.append("Heavy compression: it can hide or imitate the signals used.")
        if features.get("temporal.diff_mean", 1.0) < 0.05:
            warn.append("Almost no motion: temporal cues carry little information.")
        return warn


class CalibrationNarrator:
    def __init__(self, bundle: ModelBundle) -> None:
        self._bins = bundle.manifest.get("reliability", [])

    def narrate(self, p: float) -> str:
        for b in self._bins:
            if (
                b["lo"] <= p <= b["hi"]
                and b["n"] >= 3
                and b["observed_fake"] == b["observed_fake"]
            ):
                return (
                    f"Among {int(b['n'])} training videos scored between {b['lo']:.0%} and "
                    f"{b['hi']:.0%} (out-of-fold), about {b['observed_fake']:.0%} were actually AI."
                )
        return "Too few training videos fell near this score to state how often it was right."


class CounterfactualHint:
    def hint(self, evidence: list[EvidenceItem], verdict_ai: bool) -> str:
        if not evidence:
            return "No single feature dominates, so no simple change would flip this."
        e = evidence[0]
        label, high_m, low_m = phrase(e.feature)
        was_high = e.percentile_real >= 50
        want = "lower" if was_high else "higher"
        meaning = low_m if was_high else high_m
        other = "real" if verdict_ai else "AI"
        return (
            f"Model behaviour, not proof: a {want} {label} ({meaning}) would move this "
            f"video towards {other}."
        )


class JustificationBuilder:
    def __init__(
        self,
        bundle: ModelBundle,
        explainer: ShapExplainer,
        cfg_clip: tuple[float, float],
    ) -> None:
        self._b, self._ex, self._clip = bundle, explainer, cfg_clip
        self._cmp = PercentileComparer(bundle)
        self._sel = EvidenceSelector(bundle, self._cmp)
        self._nov = NoveltyChecker(bundle)
        self._qual = QualityChecker()
        self._cal = CalibrationNarrator(bundle)
        self._cf = CounterfactualHint()

    def _band(self, x: NDArray[np.float64], p_cal: float) -> tuple[float, float, str]:
        est = getattr(self._b.estimator, "estimators_", None)
        if (
            est is not None
            and hasattr(est[0], "predict_proba")
            and not isinstance(est[0], np.ndarray)
        ):
            try:
                votes = np.array([t.predict_proba(x.reshape(1, -1))[0, 1] for t in est])
                lo, hi = np.percentile(votes, [10, 90])
                cal = self._b.calibrator.transform(np.array([lo, hi]))
                return (
                    float(cal[0]),
                    float(cal[1]),
                    "Spread of the individual trees' votes (10th to 90th percentile), calibrated.",
                )
            except (IndexError, ValueError, AttributeError):
                pass
        return (
            max(p_cal - 0.1, 0.0),
            min(p_cal + 0.1, 1.0),
            "Approximate: plus or minus 0.10 around the estimate.",
        )

    def build(
        self,
        x: NDArray[np.float64],
        features: dict[str, float],
        meta: dict[str, Any],
        frame_stats: list[dict[str, float]],
        thumbs: list[str],
        stability: StabilityResult | None = None,
    ) -> JustificationReport:
        raw = self._ex.raw_output(x.reshape(1, -1))
        p_raw = self._ex.to_probability(raw)
        p_cal = float(self._b.calibrator.transform(p_raw)[0])
        p = float(np.clip(p_cal, *self._clip))
        low, high = self._b.thresholds
        verdict = (
            Verdict.LIKELY_AI
            if p_cal > high
            else Verdict.LIKELY_REAL
            if p_cal < low
            else Verdict.UNCERTAIN
        )
        contrib = self._ex.contributions(x.reshape(1, -1))[0]
        verdict_ai = p_cal >= 0.5
        pro, con = self._sel.select(x, contrib, verdict_ai)
        b_lo, b_hi, b_note = self._band(x, p_cal)
        nov, outside, nov_note = self._nov.check(x)
        m = self._b.manifest
        auc = m["metrics"]["nested_auc"]
        ranked = pro or con
        top_name = ranked[0].feature if ranked else "noise.x"
        frames = pick_frames(frame_stats, top_name, thumbs)
        return JustificationReport(
            p_fake=p,
            verdict=verdict.value,
            band_low=b_lo,
            band_high=b_hi,
            band_note=b_note,
            evidence_for=pro,
            counter_evidence=con,
            counterfactual=self._cf.hint(pro, verdict_ai),
            reliability=Reliability(
                novelty_score=nov,
                outside_training=outside,
                novelty_note=nov_note,
                quality_warnings=self._qual.check(meta, features),
                calibration_statement=self._cal.narrate(p_cal),
                stability=stability,
            ),
            model_level=ModelLevel(
                model_name=self._b.model_name,
                version=self._b.version,
                cv_auc=float(auc["point"]),
                cv_auc_ci=[float(v) for v in auc["ci95"]],
                reason=str(m.get("selection_reason", "")),
                limitations=LIMITATIONS,
            ),
            frames=[FrameItem(**f) for f in frames],
        )


def _checking_section(report: JustificationReport) -> str:
    """What was examined and how, so someone else can repeat the test."""
    e = html.escape
    v, s = report.video_info, report.sampling
    facts = [f"Made on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC."]
    if v:
        facts.append(
            f"File: {v.get('duration_s', 0)} s, {v.get('width', '?')} x "
            f"{v.get('height', '?')}, {v.get('codec', '?')}."
        )
    if times := s.get("timestamps_s"):
        facts.append(
            f"{s.get('frames_sampled', len(times))} frames read, "
            f"{s.get('seconds_examined', 0)} s examined, from {times[0]} to "
            f"{times[-1]} s."
        )
    rows = "".join(f"<li>{e(x)}</li>" for x in [*facts, *report.reasoning])
    checks = "".join(
        f"<li>{'OK' if c.get('ok') else 'CHECK'}: {e(str(c.get('check', '')))} "
        f"({e(str(c.get('detail', '')))})</li>"
        for c in report.verification
    )
    return (
        f"<h2>What was examined</h2><ul>{rows}</ul>"
        + (f"<h2>Checks run</h2><ul>{checks}</ul>" if checks else "")
        + "<h2>How to check this result</h2><p>Upload the same original file again "
        "and compare the score and the model version. A re-saved or re-shared copy "
        "can score differently. This report is not signed and can be edited, so "
        "trust the repeat test over the document.</p>"
    )


def render_html(report: JustificationReport) -> str:
    """Fixed template. Every dynamic value goes through html.escape; no video inside."""
    e = html.escape

    def items(rows: list[EvidenceItem]) -> str:
        return "".join(f"<li>{e(r.sentence)}</li>" for r in rows) or "<li>None.</li>"

    if report.frame_scores and not report.evidence_for and not report.counter_evidence:
        bars = "".join(
            f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0;font-size:12px'>"
            f"<span style='width:58px'>{report.frame_times[i]:.1f} s</span>"
            if report.frame_times
            else f"<span style='width:58px'>Frame {i + 1}</span>"
            f"<div style='flex:1;height:8px;background:#e2e8f0;border-radius:4px;overflow:hidden'>"
            f"<div style='width:{min(max(v, 0.0), 1.0) * 100:.0f}%;height:100%;"
            f"background:{'#dc2626' if v >= 0.5 else '#059669'}'></div></div>"
            f"<span style='width:38px;text-align:right'>{v:.0%}</span></div>"
            for i, v in enumerate(report.frame_scores)
        )
        why_section = f"<h2>AI score through each sampled part</h2><p>{e(report.counterfactual)}</p>{bars}"
    else:
        why_section = (
            f"<h2>Why this verdict</h2><ul>{items(report.evidence_for)}</ul>"
            f"<h2>What argues against it</h2><ul>{items(report.counter_evidence)}</ul>"
            f"<p>{e(report.counterfactual)}</p>"
        )

    frames = "".join(
        (
            f'<figure><img alt="frame" src="data:image/jpeg;base64,{e(f.thumb, quote=True)}">'
            + (
                f'<img alt="grad-cam" src="data:image/jpeg;base64,{e(f.cam_thumb, quote=True)}" style="margin-left:4px">'
                if f.cam_thumb
                else ""
            )
            + f"<figcaption>{e(f.reason)}</figcaption></figure>"
        )
        for f in report.frames
    )
    r = report.reliability
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'\">"
        "<title>TruthLens report</title><style>body{font-family:sans-serif;max-width:760px;margin:2em auto;color:#0f172a}"
        "figure{display:inline-block;margin:4px}img{border-radius:6px}</style></head><body>"
        f"<h1>TruthLens report</h1><p><b>{e(report.verdict)}</b>: probability of AI {report.p_fake:.2f} "
        f"(band {report.band_low:.2f} to {report.band_high:.2f}). {e(report.band_note)}</p>"
        f"{why_section}"
        f"{_checking_section(report)}"
        f"<h2>How reliable</h2><p>{e(r.novelty_note)}</p><p>{e(r.calibration_statement)}</p>"
        f"<ul>{''.join(f'<li>{e(w)}</li>' for w in r.quality_warnings)}</ul>"
        f"<h2>Why this model</h2><p>{e(report.model_level.model_name)} {e(report.model_level.version)}; "
        f"grouped-CV AUC {report.model_level.cv_auc:.2f}. {e(report.model_level.reason)}</p>"
        f"<ul>{''.join(f'<li>{e(x)}</li>' for x in report.model_level.limitations)}</ul>"
        f"<h2>Frames</h2>{frames}<p><i>{e(report.disclaimer)}</i></p></body></html>"
    )
