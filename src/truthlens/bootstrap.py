"""Composition root: the only place concrete classes are wired together."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from truthlens.config import AppConfig, Settings, load_config
from truthlens.domain.interfaces import AnalysisBackend
from truthlens.errors import ModelUnavailable
from truthlens.ingest.backend import SubprocessBackend
from truthlens.jobs.handlers import build_handlers
from truthlens.jobs.runner import JobRunner
from truthlens.jobs.store import JobStore
from truthlens.modeling.store import ModelRegistry
from truthlens.services.detection_service import DetectionService


@dataclass
class Deps:
    cfg: AppConfig
    settings: Settings
    backend: AnalysisBackend
    registry: ModelRegistry
    jobs: JobStore
    docs_dir: Path
    work_dir: Path
    runner: JobRunner = field(init=False)

    def folders(self) -> dict[str, Path]:
        """Server-approved folders. The only place a request name becomes a path."""
        s = self.settings
        return {"data": s.data_root, "sample": s.sample_dir, "testdata": s.test_dir}

    def frozen(self) -> bool:
        """Runtime freeze state (work/freeze.json) overrides the environment flag."""
        marker = self.work_dir / "freeze.json"
        if marker.exists():
            return bool(json.loads(marker.read_text()).get("frozen"))
        return self.settings.model_frozen

    def set_frozen(self, frozen: bool) -> None:
        (self.work_dir / "freeze.json").write_text(json.dumps({"frozen": frozen}))

    def service(self) -> DetectionService:
        """A fresh service bound to the current model (hash-verified on load)."""
        try:
            bundle = self.registry.load()
        except ModelUnavailable:
            return DetectionService(self.cfg, self.backend, None)
        return DetectionService(self.cfg, self.backend, bundle)


def build_deps(
    settings: Settings | None = None,
    cfg: AppConfig | None = None,
    autostart: bool = True,
) -> Deps:
    settings = settings or Settings()
    cfg = cfg or load_config(settings.config_path)
    backend = SubprocessBackend(cfg.limits.decode_timeout_s)
    registry = ModelRegistry(settings.model_dir)
    work = settings.work_dir
    work.mkdir(parents=True, exist_ok=True)
    jobs = JobStore(work / "jobs.sqlite")
    deps = Deps(
        cfg,
        settings,
        backend,
        registry,
        jobs,
        settings.project_root / "docs",
        work,
    )
    deps.runner = JobRunner(
        jobs, build_handlers(deps), cfg.jobs.queue_limit, cfg.jobs.timeout_s, autostart
    )
    return deps
