from pathlib import Path

import numpy as np
import pytest

from truthlens.cnn.artifact import load_branch, save_branch
from truthlens.cnn.v3 import fit_linear_branch
from truthlens.errors import IntegrityError, ModelUnavailable


def _branch() -> tuple[object, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 1, (30, 6)), rng.normal(1.5, 1, (30, 6))])
    y = np.array([0] * 30 + [1] * 30)
    groups = [f"real:{i % 3}" for i in range(30)] + [f"ai:{i % 3}" for i in range(30)]
    return fit_linear_branch(x, y, groups, seed=0), x


def test_roundtrip_and_versions(tmp_path: Path) -> None:
    branch, x = _branch()
    v1 = save_branch(tmp_path, branch, {"model_name": "t"})  # type: ignore[arg-type]
    v2 = save_branch(tmp_path, branch, {"model_name": "t"})  # type: ignore[arg-type]
    assert (v1, v2) == ("v0001", "v0002")
    loaded = load_branch(tmp_path)
    assert loaded.version == "v0002"
    a = loaded.branch.predict(x)
    b = branch.predict(x)  # type: ignore[attr-defined]
    assert np.allclose(a, b)


def test_tampered_model_is_refused(tmp_path: Path) -> None:
    branch, _ = _branch()
    v = save_branch(tmp_path, branch, {})  # type: ignore[arg-type]
    with (tmp_path / v / "model.skops").open("ab") as f:
        f.write(b"x")
    with pytest.raises(IntegrityError):
        load_branch(tmp_path)


def test_no_model_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailable):
        load_branch(tmp_path / "missing")
