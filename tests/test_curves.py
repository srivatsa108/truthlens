"""ROC, calibration and verdict plots: known inputs give known counts and files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from truthlens.modeling.calibration import reliability_bins
from truthlens.modeling.curves import FIGURE_NAMES, verdict_counts, write_curves


def test_verdict_counts_known_values() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.5, 0.5, 0.8, 0.9])
    got = verdict_counts(y, p, 0.3, 0.7)
    assert got.tolist() == [[2, 1, 0], [0, 1, 2]]
    assert got.sum() == len(y)


def test_write_curves_creates_pngs(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    y = np.array([0] * 30 + [1] * 30)
    p = np.clip(y * 0.4 + rng.uniform(0.1, 0.5, 60), 0, 1)
    names = write_curves(
        y, p, p, reliability_bins(p, y), (0.9, 0.8, 0.95), (0.3, 0.7), tmp_path / "f"
    )
    assert names == list(FIGURE_NAMES)
    for n in names:
        data = (tmp_path / "f" / n).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
