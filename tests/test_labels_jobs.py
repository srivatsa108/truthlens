from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ADMIN_KEY, USER_KEY
from truthlens.api.main import create_app
from truthlens.bootstrap import Deps
from truthlens.jobs.csv_validator import validate_predictions_csv
from truthlens.jobs.runner import JobRunner
from truthlens.jobs.store import JobStore
from truthlens.modeling.labels import CsvLabelSource, FolderLabelSource, list_videos

U = {"X-API-Key": USER_KEY}
A = {"X-API-Key": ADMIN_KEY}
EXT = ["mp4", "mov", "webm"]


def test_folder_label_source_maps_labels_and_ignores_hidden(tmp_path: Path) -> None:
    (tmp_path / "r").mkdir()
    (tmp_path / "f").mkdir()
    for n in ("a.mp4", ".DS_Store", "._a.mp4", "notes.txt", "Thumbs.db"):
        (tmp_path / "r" / n).write_bytes(b"x")
    (tmp_path / "f" / "b.MP4").write_bytes(b"x")
    items = FolderLabelSource(tmp_path / "r", tmp_path / "f", EXT).labeled()
    assert {(i.name, i.label) for i in items} == {("a.mp4", 0), ("b.MP4", 1)}


def test_csv_label_source_maps_ai_to_one_and_reports_issues(tmp_path: Path) -> None:
    for sub, n in (("Real", "r1.mp4"), ("AI", "a1.mp4"), ("AI", "orphan.mp4")):
        (tmp_path / sub).mkdir(exist_ok=True)
        (tmp_path / sub / n).write_bytes(b"x")
    (tmp_path / "labels.csv").write_text(
        "filename,label,label_id\nReal/r1.mp4,Real,0\nAI/a1.mp4,AI,1\nAI/ghost.mp4,AI,1\n"
    )
    src = CsvLabelSource(tmp_path, EXT)
    assert {(i.name, i.label) for i in src.labeled()} == {("r1.mp4", 0), ("a1.mp4", 1)}
    issues = src.issues()
    assert issues.missing_files == ["AI/ghost.mp4"]
    assert issues.unlisted_files == ["AI/orphan.mp4"]


def test_list_videos_missing_folder(tmp_path: Path) -> None:
    assert list_videos(tmp_path / "nope", EXT) == []


def test_user_key_gets_403_on_jobs_and_missing_key_401(deps: Deps) -> None:
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    assert c.post("/v1/jobs/dummy", headers=U).status_code == 403
    assert c.get("/v1/folders", headers=U).status_code == 403
    assert c.post("/v1/jobs/dummy").status_code == 401


def test_folder_names_are_server_side_only(deps: Deps) -> None:
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    for bad in ("../", "/etc", "data/../..", "other"):
        r = c.post("/v1/jobs/batch", headers=A, json={"params": {"folder": bad}})
        assert r.status_code == 422, bad
    names = {f["name"] for f in c.get("/v1/folders", headers=A).json()}
    assert names == {"data", "sample", "testdata"}


def _wait(c: TestClient, job_id: str, want: set[str], timeout: float = 60) -> dict:  # type: ignore[type-arg]
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/v1/jobs/{job_id}", headers=A).json()
        if j["status"] in want:
            return j  # type: ignore[no-any-return]
        time.sleep(0.05)
    raise AssertionError(f"job did not reach {want}: {j}")


def test_dummy_job_runs_with_progress(deps: Deps) -> None:
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    jid = c.post(
        "/v1/jobs/dummy", headers=A, json={"params": {"steps": 4, "delay": 0.02}}
    ).json()["job_id"]
    j = _wait(c, jid, {"done"})
    assert j["progress"] == 1.0 and j["result"] == {"steps": 4}


def test_cancel_running_job(deps: Deps) -> None:
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    jid = c.post(
        "/v1/jobs/dummy", headers=A, json={"params": {"steps": 100, "delay": 0.1}}
    ).json()["job_id"]
    time.sleep(0.4)
    assert c.delete(f"/v1/jobs/{jid}", headers=A).status_code == 200
    assert _wait(c, jid, {"cancelled"})["status"] == "cancelled"


def test_second_job_is_queued_and_limit_enforced(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "j.sqlite")
    gate: list[float] = []

    def slow(ctx):  # type: ignore[no-untyped-def]
        time.sleep(0.3)
        gate.append(time.time())
        return {}

    runner = JobRunner(store, {"slow": slow}, queue_limit=2, timeout_s=30)
    a, b = runner.submit("slow"), runner.submit("slow")
    from truthlens.errors import TooManyRequests

    with pytest.raises(TooManyRequests):
        runner.submit("slow")
    time.sleep(1.0)
    assert store.get(a)["status"] == "done" and store.get(b)["status"] == "done"  # type: ignore[index]
    assert gate[1] - gate[0] >= 0.25  # ran one after the other


def test_job_timeout(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "j.sqlite")

    def spin(ctx):  # type: ignore[no-untyped-def]
        for _ in range(100):
            time.sleep(0.05)
            ctx.progress(0.1)
        return {}

    runner = JobRunner(store, {"spin": spin}, queue_limit=2, timeout_s=1)
    jid = runner.submit("spin")
    time.sleep(2.0)
    assert store.get(jid)["status"] == "cancelled"  # type: ignore[index]


def test_csv_validator() -> None:
    names = ["a b.mp4", "Ü.MP4", "c.mp4"]
    good = "filename,p_fake\n" + "".join(f"{n},0.5\n" for n in names)
    assert validate_predictions_csv(good, names) == []
    assert validate_predictions_csv(good.replace("filename", "name"), names)
    assert validate_predictions_csv(good + "d.mp4,0.5\n", names)  # extra row
    assert validate_predictions_csv("filename,p_fake\na b.mp4,0.5\n", names)  # missing
    assert validate_predictions_csv(
        good.replace("Ü.MP4", "a b.mp4"), names
    )  # duplicate
    assert validate_predictions_csv(
        good.replace("c.mp4,0.5", "c.mp4,1.2"), names
    )  # range
    assert validate_predictions_csv(good.replace("c.mp4,0.5", "c.mp4,nan"), names)
    assert validate_predictions_csv(
        good.replace("a b.mp4", "A B.mp4"), names
    )  # case matters
