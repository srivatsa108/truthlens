from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.synth import make_dataset, make_video
from truthlens.bootstrap import Deps, build_deps
from truthlens.config import AppConfig, Settings, load_config

USER_KEY = "u" * 40
ADMIN_KEY = "a" * 40


@pytest.fixture(scope="session")
def tmp_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("proj")


TOML = Path(__file__).resolve().parents[1] / "config" / "truthlens.toml"


@pytest.fixture(scope="session")
def full_cfg() -> AppConfig:
    return load_config(TOML)


@pytest.fixture(scope="session")
def cfg(full_cfg: AppConfig) -> AppConfig:
    """Same settings as production, with a smaller search so tests stay fast."""
    raw = full_cfg.model_dump()
    raw["model"].update(
        search_budget=3,
        n_estimators=60,
        candidates=["logistic", "tree", "rf", "gb", "mlp"],
    )
    raw["rigor"].update(n_bootstrap=60, n_permutations=5)
    raw["cv"].update(n_repeats=2, n_splits=3, n_groups=6)
    return AppConfig.model_validate(raw)


@pytest.fixture(scope="session")
def synth_data(tmp_root: Path) -> Path:
    make_dataset(tmp_root / "data", n_per_class=14)
    return tmp_root / "data"


@pytest.fixture(scope="session")
def settings(tmp_root: Path, synth_data: Path) -> Settings:
    (tmp_root / "sample").mkdir(exist_ok=True)
    (tmp_root / "testdata").mkdir(exist_ok=True)
    os.environ["TRUTHLENS_CONFIG_PATH"] = str(
        Path(__file__).resolve().parents[1] / "config" / "truthlens.toml"
    )
    return Settings(
        project_root=tmp_root,
        data_root=tmp_root / "data",
        sample_dir=tmp_root / "sample",
        test_dir=tmp_root / "testdata",
        model_dir=tmp_root / "models",
        cache_dir=tmp_root / "cache",
        work_dir=tmp_root / "work",
        config_path=Path(__file__).resolve().parents[1] / "config" / "truthlens.toml",
        user_key=USER_KEY,
        admin_key=ADMIN_KEY,
        auth_disabled=False,
    )


@pytest.fixture(scope="session")
def deps(settings: Settings, cfg: AppConfig) -> Deps:
    # The worker subprocess reads these from the environment.
    os.environ["TRUTHLENS_CACHE_DIR"] = str(settings.cache_dir)
    return build_deps(settings, cfg)


@pytest.fixture()
def one_video(tmp_path: Path) -> Path:
    return make_video(tmp_path / "clip.mp4", "real", seed=3)
