"""The downloaded report must be enough for someone else to check the result."""

from __future__ import annotations

from truthlens.explain.justification import (
    JustificationReport,
    ModelLevel,
    Reliability,
    render_html,
)


def test_report_carries_what_a_second_tester_needs() -> None:
    evil = "<b>x</b>"
    report = JustificationReport(
        p_fake=0.9, verdict="likely AI", band_low=0.8, band_high=0.95, band_note="n",
        evidence_for=[], counter_evidence=[], counterfactual="c",
        reliability=Reliability(novelty_score=0, outside_training=False, novelty_note="", quality_warnings=[], calibration_statement="s"),
        model_level=ModelLevel(model_name="TraceNet", version="v0001", cv_auc=0.88, cv_auc_ci=[0.87, 0.9], reason="r", limitations=[]),
        frames=[],
        video_info={"duration_s": 240.0, "width": 1280, "height": 720, "codec": evil},
        sampling={"timestamps_s": [0.0, 238.75], "seconds_examined": 20.0, "frames_sampled": 80},
        reasoning=["Called likely AI because of the score."],
        verification=[{"check": "Model file verified (SHA-256)", "ok": True, "detail": "ca051f63cbd2"}],
    )  # fmt: skip
    out = render_html(report)
    for wanted in (
        "Made on", "240.0 s", "1280 x 720", "20.0 s examined", "0.0 to 238.75 s",
        "Called likely AI", "ca051f63cbd2", "How to check this result", "not signed",
    ):  # fmt: skip
        assert wanted in out, wanted
    assert evil not in out and "&lt;b&gt;" in out
