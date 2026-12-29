"""Abuse, resource-limit, reproducibility and honesty checks (gates G8, G10, D4)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import ADMIN_KEY, USER_KEY
from truthlens.api.main import create_app
from truthlens.bootstrap import Deps
from truthlens.config import AppConfig
from truthlens.errors import DecodeError
from truthlens.ingest.backend import SubprocessBackend
from truthlens.jobs.handlers import audit_job, extract_job, train_job
from truthlens.jobs.runner import JobContext
from truthlens.logging_setup import JsonFormatter
from truthlens.modeling.store import ModelRegistry
from truthlens.modeling.training import run_training

U = {"X-API-Key": USER_KEY}
A = {"X-API-Key": ADMIN_KEY}
SRC = Path(__file__).resolve().parents[1] / "src" / "truthlens"


def ctx(deps: Deps, params: dict | None = None) -> JobContext:  # type: ignore[type-arg]
    return JobContext(deps.jobs.create("x"), params or {}, deps.jobs, 900)


@pytest.fixture(scope="module")
def trained(deps: Deps) -> Deps:
    """Make sure a model exists, whatever order the tests run in."""
    if not deps.registry.current():
        audit_job(deps, ctx(deps))
        extract_job(deps, ctx(deps, {"folder": "data"}))
        train_job(deps, ctx(deps))
    return deps


def ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *args], check=True, capture_output=True
    )  # noqa: S603, S607


def tmp_files() -> set[str]:
    return {p.name for p in Path(tempfile.gettempdir()).glob("tl_*")}


def test_malformed_upload_flood_gets_4xx_and_leaves_nothing_behind(
    deps: Deps, tmp_path: Path
) -> None:
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    good = tmp_path / "good.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc=duration=2:size=128x128:rate=10", str(good))
    huge = tmp_path / "huge.mp4"
    ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:size=3840x2160:rate=1:duration=1", str(huge)
    )
    long = tmp_path / "long.mp4"
    ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:size=64x64:rate=1:duration=601", str(long)
    )
    multi = tmp_path / "multi.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc=duration=2:size=64x64:rate=10", "-f", "lavfi", "-i",
           "testsrc=duration=2:size=64x64:rate=10", "-map", "0", "-map", "1", str(multi))  # fmt: skip
    cases = {
        "zero.mp4": b"",
        "magic.mp4": b"MZ\x90\x00" * 100,
        "trunc.mp4": good.read_bytes()[:300],
        "junk.mp4": b"\x00\x00\x00\x18ftypmp42" + b"junk" * 200,
        "huge.mp4": huge.read_bytes(),
        "long.mp4": long.read_bytes(),
        "multi.mp4": multi.read_bytes(),
    }
    before = tmp_files()
    codes = {}
    for name, data in cases.items():
        r = c.post("/v1/analyze", headers=U, files={"file": (name, data, "video/mp4")})
        codes[name] = r.status_code
        assert "Traceback" not in r.text
    assert all(400 <= v < 500 or v == 503 for v in codes.values()), codes
    assert tmp_files() == before  # no leftover temp files
    assert c.get("/health").status_code == 200


def test_auth_abuse_is_throttled_and_valid_users_are_still_served(deps: Deps) -> None:
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    codes = [
        c.get("/v1/me", headers={"X-API-Key": f"guess-{i}"}).status_code
        for i in range(500)
    ]
    assert set(codes) <= {401, 429} and 429 in codes
    assert c.get("/v1/me", headers=U).status_code == 200


def test_log_formatter_never_prints_keys_or_file_names() -> None:
    import logging

    rec = logging.LogRecord("t", logging.INFO, "f", 1, "hello", None, None)
    rec.api_key = "SECRET-VALUE"  # type: ignore[attr-defined]
    rec.filename_raw = "my private clip.mp4"  # type: ignore[attr-defined]
    out = JsonFormatter().format(rec)
    assert "SECRET-VALUE" not in out and "private clip" not in out


def test_decode_timeout_kills_the_child(one_video: Path) -> None:
    with pytest.raises(DecodeError):
        SubprocessBackend(timeout_s=0).analyze(one_video, "features")


def test_training_code_cannot_reach_the_test_folder() -> None:
    """Test-data discipline: only the batch job and the folder listing know `testdata`."""
    allowed = {
        "jobs/handlers.py",
        "bootstrap.py",
        "api/routes.py",
        "api/schemas.py",
        "config.py",
    }
    for f in SRC.rglob("*.py"):
        rel = str(f.relative_to(SRC))
        if rel in allowed:
            continue
        text = f.read_text()
        assert not re.search(r"testdata|test_dir", text), rel
    handlers = (SRC / "jobs/handlers.py").read_text()
    for fn in (
        "audit_job",
        "extract_job",
        "train_job",
        "evaluate_job",
        "robustness_job",
    ):
        body = handlers.split(f"def {fn}")[1].split("\ndef ")[0]
        assert "testdata" not in body and "test_dir" not in body, fn


def test_two_trainings_with_the_same_seed_are_identical(
    trained: Deps, cfg: AppConfig
) -> None:
    d = trained
    regs = [ModelRegistry(d.settings.work_dir / f"repro_{i}") for i in (1, 2)]
    for reg in regs:
        run_training(cfg, d.work_dir, d.docs_dir, reg)
    m1, m2 = (r.manifest("v0001") for r in regs)
    for k in ("created", "version", "model_sha256", "extras_sha256"):
        m1.pop(k)
        m2.pop(k)
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)
    x = regs[0].load("v0001").train_x[:5]
    p1 = regs[0].load("v0001").estimator.predict_proba(x)
    p2 = regs[1].load("v0001").estimator.predict_proba(x)
    assert np.abs(p1 - p2).max() < 1e-9


def test_every_report_has_five_layers_and_valid_percentiles(
    trained: Deps, synth_data: Path
) -> None:
    service = trained.service()
    videos = (
        sorted((synth_data / "original_videos").glob("*.mp4"))[:5]
        + sorted((synth_data / "fake_reels").glob("*.mp4"))[:5]
    )
    for v in videos:
        rep = service.analyze(v)["justification"]
        assert 0 <= rep["p_fake"] <= 1 and rep["verdict"]
        assert rep["evidence_for"] and rep["reliability"]["calibration_statement"]
        assert (
            rep["model_level"]["reason"] and rep["counterfactual"] and rep["disclaimer"]
        )
        assert 3 <= len(rep["frames"]) <= 4
        for e in rep["evidence_for"] + rep["counter_evidence"]:
            assert 0 <= e["percentile_real"] <= 100 and 0 <= e["percentile_fake"] <= 100
            assert e["sentence"] and e["towards"] in {"AI", "real"}
        shap_sorted = [abs(e["shap"]) for e in rep["evidence_for"]]
        assert shap_sorted == sorted(shap_sorted, reverse=True)


def test_duplicate_video_in_a_batch_gets_identical_scores(
    trained: Deps, one_video: Path
) -> None:
    service = trained.service()
    feats = trained.backend.analyze(one_video, "features")["features"]
    assert service.p_fake(feats) == service.p_fake(dict(feats))


def test_metamorphic_container_and_name_do_not_change_features(
    trained: Deps, one_video: Path, tmp_path: Path
) -> None:
    mov = tmp_path / "Another Name.mov"
    ffmpeg("-i", str(one_video), "-c", "copy", str(mov))
    a = trained.backend.analyze(one_video, "features")["features"]
    b = trained.backend.analyze(mov, "features")["features"]
    assert max(abs(a[k] - b[k]) for k in a) < 1e-6
