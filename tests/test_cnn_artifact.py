from pathlib import Path

import numpy as np
import pytest

from truthlens.cnn.artifact import KIND, current_kind, load_cnn, save_cnn
from truthlens.cnn.v3 import FittedLinearBranch, fit_linear_branch
from truthlens.errors import IntegrityError, ModelUnavailable
from truthlens.modeling.store import ModelRegistry


def _branch() -> tuple[FittedLinearBranch, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 1, (30, 6)), rng.normal(1.5, 1, (30, 6))])
    y = np.array([0] * 30 + [1] * 30)
    groups = [f"real:{i % 3}" for i in range(30)] + [f"ai:{i % 3}" for i in range(30)]
    return fit_linear_branch(x, y, groups, seed=0), x


def _manifest() -> dict[str, object]:
    return {"model_name": "t", "thresholds": {"low": 0.35, "high": 0.65}}


def test_roundtrip_through_the_registry(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path)
    assert current_kind(reg) is None
    branch, x = _branch()
    v = save_cnn(reg, branch, x, _manifest())
    assert v == "v0001" and reg.current() == v and current_kind(reg) == KIND
    loaded = load_cnn(reg)
    assert np.allclose(loaded.branch.predict(x), branch.predict(x))
    assert loaded.train_pooled.shape == x.shape


def test_tampered_model_is_refused(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path)
    branch, x = _branch()
    v = save_cnn(reg, branch, x, _manifest())
    with (tmp_path / v / "model.skops").open("ab") as f:
        f.write(b"x")
    with pytest.raises(IntegrityError):
        load_cnn(reg)


def test_no_model_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailable):
        load_cnn(ModelRegistry(tmp_path))
