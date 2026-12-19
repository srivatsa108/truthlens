"""Unit tests for CNN v3 pooling, source balancing, calibration, and forensics."""

from __future__ import annotations

import numpy as np

from truthlens.cnn.forensics import FORENSIC_NAMES, extract_forensic_vector
from truthlens.cnn.v3 import (
    compute_metrics,
    fit_linear_branch,
    fit_platt,
    pool_embeddings,
    source_balanced_weights,
)


def test_pool_embeddings_shapes_and_l2_invariance() -> None:
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(6, 16, 12)).astype(np.float32)
    p_mean = pool_embeddings(emb, l2_norm=True, include_temporal=False)
    p_scaled = pool_embeddings(emb * 7.5, l2_norm=True, include_temporal=False)
    assert p_mean.shape == (6, 12)
    np.testing.assert_allclose(p_mean, p_scaled, atol=1e-5)

    p_temp = pool_embeddings(emb, l2_norm=True, include_temporal=True)
    assert p_temp.shape == (6, 27)  # 12 mean + 12 std + 3 cosine stats
    assert np.all(np.isfinite(p_temp))


def test_source_balanced_weights_equalize_sources_and_classes() -> None:
    groups = ["r:a"] * 9 + ["r:b"] * 1 + ["a:x"] * 2 + ["a:y"] * 2
    y = np.array([0] * 10 + [1] * 4, dtype=int)
    w = source_balanced_weights(groups, y)
    assert np.isclose(w[y == 0].sum(), w[y == 1].sum())
    assert np.isclose(w[:9].sum(), w[9:10].sum())
    assert np.isclose(w[10:12].sum(), w[12:14].sum())


def test_fit_linear_branch_and_platt_are_monotonic() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 16)).astype(np.float64)
    y = np.array([0] * 30 + [1] * 30, dtype=int)
    x[y == 1] += 1.5
    groups = [f"r:{i % 3}" if y[i] == 0 else f"a:{i % 6}" for i in range(60)]
    br = fit_linear_branch(x, y, groups, source_balanced=True, calibrate=True, seed=0)
    p = br.predict(x)
    assert p.shape == (60,)
    assert np.all((p >= 0.0) & (p <= 1.0))
    m = compute_metrics(y, p)
    assert m.auc > 0.9

    # Monotonicity guard on degenerate scores
    pl = fit_platt(np.linspace(0.9, 0.1, 20), np.array([0] * 10 + [1] * 10))
    assert pl.a > 0.0


def test_extract_forensic_vector_shape_and_finite() -> None:
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 256, size=(8, 64, 64, 3), dtype=np.uint8)
    vec = extract_forensic_vector(frames)
    assert vec.shape == (len(FORENSIC_NAMES),)
    assert np.all(np.isfinite(vec))
