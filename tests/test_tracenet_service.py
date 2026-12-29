"""TraceNet from registry to verdict, with a tiny random model and a synthetic video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.synth import make_video
from truthlens.bootstrap import build_deps
from truthlens.cnnrnn.artifact import KIND, load_tracenet, save_tracenet
from truthlens.cnnrnn.model import TraceNet
from truthlens.config import Settings
from truthlens.domain.models import Verdict
from truthlens.errors import ConfigError
from truthlens.jobs.handlers import evaluate_job, robustness_job
from truthlens.modeling.store import ModelRegistry
from truthlens.services.trace_detection_service import (
    hidden_parts_note,
    sampling_facts,
    suspicious_ranges,
)
from truthlens.services.verify import quick_verify


def _manifest() -> dict[str, object]:
    return {
        "model_name": "TraceNet",
        "platt": [1.0, 0.0],
        "thresholds": {"low": 0.35, "high": 0.65},
        "metrics": {"nested_auc": {"point": 0.5, "ci95": [0.4, 0.6]}},
    }


def _tiny() -> TraceNet:
    torch.manual_seed(0)
    return TraceNet(width=4, trace_width=4, hidden=8).eval()


def test_saved_model_scores_the_same_after_loading(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "models")
    model = _tiny()
    save_tracenet(registry, model, _manifest())
    loaded = load_tracenet(registry)
    x = torch.rand(1, 4, 3, 32, 32)
    assert torch.allclose(loaded.model(x), model(x))
    assert loaded.manifest["kind"] == KIND


def test_upload_is_analysed_with_heatmaps(tmp_path: Path, cfg) -> None:
    settings = Settings(model_dir=tmp_path / "models", work_dir=tmp_path / "work")
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    video = tmp_path / "clip.mp4"
    make_video(video, "real", seed=1)
    service = build_deps(settings, cfg, autostart=False).service()
    out = service.analyze(video)
    assert 0.0 <= out["p_fake"] <= 1.0
    low, high = out["confidence_band"]
    assert low <= out["p_fake"] <= high
    frames = out["justification"]["frames"]
    assert frames and all(f["cam_thumb"] for f in frames)
    assert np.isclose(service.score_video(video), out["p_fake"])


def test_quick_verify_passes(tmp_path: Path, cfg) -> None:
    registry = ModelRegistry(tmp_path / "models")
    version = save_tracenet(registry, _tiny(), _manifest())
    assert all(c["ok"] for c in quick_verify(registry, version, cfg))


@pytest.mark.parametrize("job", [evaluate_job, robustness_job])
def test_feature_model_jobs_refuse_tracenet_clearly(tmp_path: Path, cfg, job) -> None:
    settings = Settings(model_dir=tmp_path / "models", work_dir=tmp_path / "work")
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    deps = build_deps(settings, cfg, autostart=False)
    with pytest.raises(ConfigError, match="TraceNet"):
        job(deps, None)


def test_sampling_describes_every_window() -> None:
    info = {"duration_s": 10.0, "fps": 30.0, "n_frames": 300}
    s = sampling_facts({**info, "window_starts": [0.0, 4.0, 8.0]})
    assert s["frames_total"] == 300 and s["frames_sampled"] == 24
    assert (s["windows"], s["seconds_examined"]) == (3, 6.0)
    assert s["sampling_rate_hz"] == 4.0 and s["every_nth_frame"] == 8
    assert s["share_of_frames"] == round(24 / 300, 4)
    assert s["timestamps_s"][0] == 0.0 and s["timestamps_s"][-1] == 9.75


def test_stability_check_rescores_changed_copies(tmp_path: Path, cfg) -> None:
    settings = Settings(model_dir=tmp_path / "models", work_dir=tmp_path / "work")
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    video = tmp_path / "clip.mp4"
    make_video(video, "real", seed=1)
    out = build_deps(settings, cfg, autostart=False).service().analyze(video, True)
    st = out["justification"]["reliability"]["stability"]
    assert [v["name"] for v in st["variants"]] == ["crop", "blur", "recompression"]
    assert all(0.0 <= v["p_fake"] <= 1.0 and v["verdict"] for v in st["variants"])
    assert st["stable"] == all(v["verdict"] == out["verdict"] for v in st["variants"])


def test_ranges_over_the_ai_line_are_listed_and_joined() -> None:
    probs = np.array([0.1, 0.9, 0.7, 0.2, 0.8])
    starts = [0.0, 10.0, 11.0, 20.0, 30.0]
    assert suspicious_ranges(probs, starts, high=0.65, duration=31.0) == [
        {"start_s": 10.0, "end_s": 13.0, "p_fake": 0.9},
        {"start_s": 30.0, "end_s": 31.0, "p_fake": 0.8},
    ]
    assert suspicious_ranges(probs, starts, high=0.95, duration=31.0) == []


def test_a_short_ai_part_is_named_even_when_the_average_is_real() -> None:
    parts = [{"start_s": 62.0, "end_s": 64.0, "p_fake": 0.91}]
    note = hidden_parts_note(Verdict.LIKELY_REAL, parts)
    assert note and "1:02.0 to 1:04.0 (91%)" in note
    assert hidden_parts_note(Verdict.UNCERTAIN, parts)
    assert hidden_parts_note(Verdict.LIKELY_AI, parts) is None
    assert hidden_parts_note(Verdict.LIKELY_REAL, []) is None
