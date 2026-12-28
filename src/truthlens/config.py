"""Typed configuration: TOML file, environment overrides, unknown keys rejected."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from truthlens.errors import ConfigError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Limits(_Strict):
    max_upload_mb: int = Field(50, gt=0, le=2048)
    max_duration_s: float = Field(30.0, gt=0)
    max_width: int = Field(1920, gt=0)
    max_height: int = Field(1920, gt=0)
    max_frames: int = Field(900, gt=0)
    ffprobe_timeout_s: int = Field(15, gt=0)
    decode_timeout_s: int = Field(120, gt=0)
    max_filename_len: int = Field(255, gt=0)


class Ingest(_Strict):
    spatial_frames: int = Field(16, ge=2)
    windows: int = Field(4, ge=1)
    window_len: int = Field(5, ge=2)
    work_width: int = Field(360, ge=64)
    work_height: int = Field(640, ge=64)
    edge_margin_frac: float = Field(0.04, ge=0, lt=0.2)
    letterbox_dark_level: float = Field(12.0, ge=0, le=60)
    extensions: list[str] = ["mp4", "mov", "webm"]


class Features(_Strict):
    enabled: list[str] = ["temporal", "frequency", "noise", "color", "compression"]
    use_metadata: bool = False


class Cv(_Strict):
    grouping: Literal["metadata_cluster", "filename", "manual"] = "metadata_cluster"
    n_groups: int = Field(12, ge=2)
    n_splits: int = Field(5, ge=2)
    n_repeats: int = Field(3, ge=1)
    seed: int = 42


class ModelCfg(_Strict):
    candidates: list[Literal["logistic", "tree", "rf", "gb", "mlp", "ensemble"]] = [
        "logistic",
        "tree",
        "rf",
        "gb",
        "mlp",
        "ensemble",
    ]
    search_budget: int = Field(20, ge=1, le=20)
    inner_splits: int = Field(3, ge=2)
    calibration: Literal["platt", "isotonic"] = "platt"
    n_estimators: int = Field(300, ge=10)


class Verdict(_Strict):
    low: float = Field(0.35, gt=0, lt=1)
    high: float = Field(0.65, gt=0, lt=1)

    @model_validator(mode="after")
    def _ordered(self) -> Verdict:
        if self.low >= self.high:
            raise ValueError("verdict.low must be below verdict.high")
        return self


class Output(_Strict):
    clip_min: float = Field(0.02, ge=0, lt=1)
    clip_max: float = Field(0.98, gt=0, le=1)
    neutral: float = Field(0.5, ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> Output:
        if self.clip_min >= self.clip_max:
            raise ValueError("output.clip_min must be below output.clip_max")
        return self


class JobsCfg(_Strict):
    queue_limit: int = Field(4, ge=1)
    timeout_s: int = Field(3600, ge=1)


class Rigor(_Strict):
    n_bootstrap: int = Field(1000, ge=10)
    n_permutations: int = Field(50, ge=5)


class AppConfig(_Strict):
    limits: Limits = Limits()
    ingest: Ingest = Ingest()
    features: Features = Features()
    cv: Cv = Cv()
    model: ModelCfg = ModelCfg()
    verdict: Verdict = Verdict()
    output: Output = Output()
    jobs: JobsCfg = JobsCfg()
    rigor: Rigor = Rigor()

    def digest(self) -> str:
        """Stable hash of the effective config (no secrets live in here)."""
        blob = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


MIN_KEY_LEN = 32


class Settings(BaseSettings):
    """Environment-driven settings: roots, secrets, flags. Never read by the UI."""

    model_config = SettingsConfigDict(
        env_prefix="TRUTHLENS_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    project_root: Path = Path(".")
    data_root: Path = Field(
        Path("data"),
        validation_alias=AliasChoices("TRUTHLENS_DATA_ROOT", "DATA_ROOT", "data_root"),
    )
    sample_dir: Path = Field(
        Path("sample"),
        validation_alias=AliasChoices(
            "TRUTHLENS_SAMPLE_DIR", "SAMPLE_DIR", "sample_dir"
        ),
    )
    test_dir: Path = Field(
        Path("testdata"),
        validation_alias=AliasChoices("TRUTHLENS_TEST_DIR", "TEST_DIR", "test_dir"),
    )
    model_dir: Path = Field(
        Path("models"),
        validation_alias=AliasChoices(
            "TRUTHLENS_MODELS_DIR", "MODELS_DIR", "model_dir"
        ),
    )
    cache_dir: Path = Field(
        Path("features_cache"),
        validation_alias=AliasChoices("TRUTHLENS_CACHE_DIR", "CACHE_DIR", "cache_dir"),
    )
    work_dir: Path = Field(
        Path("work"),
        validation_alias=AliasChoices("TRUTHLENS_WORK_DIR", "WORK_DIR", "work_dir"),
    )
    config_path: Path = Path("config/truthlens.toml")
    user_key: str = ""
    admin_key: str = ""
    model_frozen: bool = False
    # No login: every request is served as admin. Set false to require API keys.
    auth_disabled: bool = Field(
        True, validation_alias=AliasChoices("TRUTHLENS_AUTH_DISABLED")
    )
    cors_origins: list[str] = ["http://127.0.0.1:8501", "http://localhost:8501"]

    @field_validator("user_key", "admin_key")
    @classmethod
    def _strong_key(cls, v: str) -> str:
        """Empty disables the role; anything else must be long enough to be unguessable."""
        if v and len(v) < MIN_KEY_LEN:
            raise ValueError(f"API keys must be at least {MIN_KEY_LEN} characters")
        return v

    @model_validator(mode="after")
    def _distinct_keys(self) -> Settings:
        if self.user_key and self.user_key == self.admin_key:
            raise ValueError("The user and admin keys must differ")
        return self


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """TRUTHLENS__SECTION__KEY=json-or-string overrides a TOML value."""
    for name, value in os.environ.items():
        if not name.startswith("TRUTHLENS__"):
            continue
        parts = name.removeprefix("TRUTHLENS__").lower().split("__")
        if len(parts) != 2:
            raise ConfigError(
                f"Bad override name {name!r}; use TRUTHLENS__SECTION__KEY"
            )
        try:
            parsed: Any = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        raw.setdefault(parts[0], {})[parts[1]] = parsed
    return raw


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate the TOML config; unknown keys raise ConfigError."""
    cfg_path = path or Settings().config_path
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as handle:
            raw = tomllib.load(handle)
    raw = _apply_env_overrides(raw)
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(
            f"Invalid configuration: {exc.error_count()} problem(s)"
        ) from exc


def effective_config(cfg: AppConfig) -> dict[str, Any]:
    """Config shown on the Admin page: values plus hash, secrets never included."""
    return {"config": cfg.model_dump(), "sha256": cfg.digest()}
