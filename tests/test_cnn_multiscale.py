"""Tests for multiscale CNN embedding scoring and registry promotion/rollback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from truthlens.cnn.artifact import LoadedCnn, load_cnn, save_cnn
from truthlens.cnn.detector import (
    CnnScorer,
    concat_multiscale,
    cross_source_novelty_cut,
)
from truthlens.cnn.v3 import fit_linear_branch
from truthlens.explain.justification import (
    JustificationReport,
    ModelLevel,
    Reliability,
    render_html,
)
from truthlens.modeling.store import ModelRegistry


def test_concat_multiscale_shape_and_l2_invariance() -> None:
    rng = np.random.default_rng(1)
    eg = rng.normal(size=(4, 16, 12)).astype(np.float32)
    ec = rng.normal(size=(4, 16, 12)).astype(np.float32)
    x = concat_multiscale(eg, ec, l2_norm=True, include_temporal=False)
    x_scaled = concat_multiscale(
        eg * 3.0, ec * 0.25, l2_norm=True, include_temporal=False
    )
    assert x.shape == (4, 24)
    np.testing.assert_allclose(x, x_scaled, atol=1e-5)


def test_multiscale_scorer_and_registry_rollback(
    tmp_path: Path, monkeypatch: Any
) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 16)).astype(np.float64)
    y = np.array([0] * 20 + [1] * 20, dtype=int)
    x[y == 1] += 1.5
    groups = [f"r:{i % 2}" if y[i] == 0 else f"a:{i % 4}" for i in range(40)]
    br = fit_linear_branch(x, y, groups, source_balanced=True, calibrate=True, seed=0)

    reg = ModelRegistry(tmp_path / "models")
    recipe: dict[str, Any] = {
        "l2_norm": True,
        "include_temporal": False,
        "scaler_kind": "standard",
        "source_balanced": True,
    }
    base_manifest: dict[str, Any] = {
        "model_name": "test_cnn",
        "recipe": recipe,
        "clip": [0.02, 0.98],
    }
    v1 = save_cnn(reg, br, x, base_manifest)
    v2_manifest: dict[str, Any] = {
        **base_manifest,
        "recipe": {**recipe, "multiscale": True},
    }
    v2 = save_cnn(reg, br, x, v2_manifest)
    reg.set_current(v2, "promote v2")
    assert reg.current() == v2

    # Rollback returns cleanly to v1
    assert reg.rollback() == v1
    assert reg.current() == v1

    # Mock embedder to verify score_multiscale without loading weights
    class _FakeEmbedder:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def embed(self, frames: np.ndarray) -> np.ndarray:
            n = len(frames)
            return np.ones((n, 8), dtype=np.float32)

    monkeypatch.setattr("truthlens.cnn.detector.FrameEmbedder", _FakeEmbedder)
    loaded: LoadedCnn = load_cnn(reg, v2)
    scorer = CnnScorer(loaded, tmp_path)
    frames = np.zeros((16, 160, 160, 3), dtype=np.uint8)
    crops = np.zeros((16, 2, 224, 224, 3), dtype=np.uint8)
    sc = scorer.score_multiscale(frames, crops)
    assert 0.02 <= sc.p_fake <= 0.98
    assert sc.band[0] <= sc.p_fake <= sc.band[1]
    assert sc.frame_probs.shape == (16,)


def test_cross_source_novelty_cut_ignores_same_source_siblings() -> None:
    # Two tight, orthogonal clusters (each clip has identical same-source siblings)
    rng = np.random.default_rng(0)
    a = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (10, 1)) + 0.01 * rng.normal(
        size=(10, 4)
    )
    b = np.tile(np.array([0.0, 1.0, 0.0, 0.0]), (10, 1)) + 0.01 * rng.normal(
        size=(10, 4)
    )
    x = np.vstack([a, b])
    sources = ["src:a"] * 10 + ["src:b"] * 10
    cut = cross_source_novelty_cut(x, sources, percentile=5.0)
    assert cut < 0.2  # cross-source similarity is ~0, NOT ~1.0 from siblings


def test_render_html_cnn_omits_empty_none_bullets() -> None:
    report = JustificationReport(
        p_fake=0.12,
        verdict="likely real",
        band_low=0.05,
        band_high=0.22,
        band_note="Spread across resampled frames.",
        evidence_for=[],
        counter_evidence=[],
        counterfactual="0 of 4 sampled frames score above 0.5 (mostly real-like).",
        reliability=Reliability(
            novelty_score=0.61,
            outside_training=False,
            novelty_note="Looks similar to training videos.",
            quality_warnings=[],
            calibration_statement="Calibrated out-of-fold.",
            stability=None,
        ),
        model_level=ModelLevel(
            model_name="cnn_test",
            version="v0003",
            cv_auc=0.97,
            cv_auc_ci=[0.90, 0.99],
            reason="Test reason.",
            limitations=["Small dataset."],
        ),
        frames=[],
        frame_scores=[0.1, 0.2, 0.08, 0.15],
        disclaimer="Estimate, not proof.",
    )
    out = render_html(report)
    assert "None." not in out
    assert "Frame-by-frame AI score" in out
    assert "0 of 4 sampled frames score above 0.5" in out
