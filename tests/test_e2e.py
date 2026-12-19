"""End to end on synthetic video: audit, extract, train, evaluate, detect, batch."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ADMIN_KEY, USER_KEY
from tests.synth import make_video
from truthlens.api.main import create_app
from truthlens.bootstrap import Deps
from truthlens.jobs.csv_validator import validate_predictions_csv

U = {"X-API-Key": USER_KEY}
A = {"X-API-Key": ADMIN_KEY}


@pytest.fixture(scope="module")
def client(deps: Deps) -> TestClient:
    return TestClient(create_app(deps), raise_server_exceptions=False)


def run_job(
    c: TestClient, kind: str, params: dict[str, Any] | None = None, timeout: float = 600
) -> dict[str, Any]:
    r = c.post(f"/v1/jobs/{kind}", headers=A, json={"params": params or {}})
    assert r.status_code == 202, r.text
    jid = r.json()["job_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/v1/jobs/{jid}", headers=A).json()
        if j["status"] in {"done", "failed", "cancelled"}:
            assert j["status"] == "done", j
            return j  # type: ignore[no-any-return]
        time.sleep(0.2)
    raise AssertionError("timeout")


def test_01_audit(client: TestClient) -> None:
    j = run_job(client, "audit")
    r = j["result"]
    assert r["class_counts"] == {"real": 14, "fake": 14} and r["quarantined"] == []
    assert r["n_groups"] >= 2 and set(r["metadata_only"]) == {
        "logistic",
        "random_forest",
    }


def test_02_extract_and_eda(client: TestClient, deps: Deps) -> None:
    j = run_job(client, "extract", {"folder": "data"})
    assert j["result"]["n_ok"] == 28 and j["result"]["failures"] == []
    assert j["result"]["eda"]["top"][0]["auc"] is not None
    t0 = time.time()
    run_job(client, "extract", {"folder": "data"})  # re-run is served from the cache
    assert time.time() - t0 < 30
    assert "Content EDA" in (deps.docs_dir / "EVALUATION.md").read_text()


def test_03_train_and_shipped_model(client: TestClient, deps: Deps) -> None:
    j = run_job(client, "train")
    res = j["result"]
    assert res["version"] == "v0001" and res["metrics"]["nested_auc"]["point"] > 0.8
    m = deps.registry.manifest("v0001")
    assert m["thresholds"]["low"] < m["thresholds"]["high"] and m["config_sha256"]
    assert not any(
        f.startswith("metadata.") for f in m["features"]
    )  # content features only
    assert "Chosen" in (deps.docs_dir / "MODEL_SELECTION.md").read_text()


def test_04_freeze_blocks_training(client: TestClient, deps: Deps) -> None:
    assert (
        client.post("/v1/freeze", headers=A, json={"frozen": True}).status_code == 200
    )
    assert client.post("/v1/jobs/train", headers=A, json={}).status_code == 409
    assert (
        client.post(
            "/v1/freeze", headers=A, json={"frozen": False, "phrase": "no"}
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/v1/freeze", headers=A, json={"frozen": False, "phrase": "UNFREEZE MODEL"}
        ).status_code
        == 200
    )


def test_05_detect_returns_five_layer_report(
    client: TestClient, tmp_path: Path
) -> None:
    p = make_video(tmp_path / "up.mp4", "fake", 4242)
    with p.open("rb") as f:
        r = client.post(
            "/v1/analyze?stability=true",
            headers=U,
            files={"file": ("my clip (1).mp4", f, "video/mp4")},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.02 <= body["p_fake"] <= 0.98
    j = body["justification"]
    assert (
        j["evidence_for"]
        and j["reliability"]["calibration_statement"]
        and j["model_level"]["model_name"]
    )
    assert j["reliability"]["stability"]["variants"] and 3 <= len(j["frames"]) <= 4
    assert "estimate, not proof" in j["disclaimer"]
    assert "<video" not in body["report_html"] and "my clip" not in body["report_html"]


def test_06_detect_is_deterministic_and_name_independent(
    client: TestClient, tmp_path: Path
) -> None:
    p = make_video(tmp_path / "x.mp4", "real", 77)
    out = []
    for nm in ("a.mp4", "B C.mp4"):
        with p.open("rb") as f:
            out.append(
                client.post(
                    "/v1/analyze", headers=U, files={"file": (nm, f, "video/mp4")}
                ).json()["p_fake"]
            )
    assert out[0] == out[1]


def test_07_model_hash_check_blocks_detect(
    client: TestClient, deps: Deps, tmp_path: Path
) -> None:
    path = deps.settings.model_dir / "v0001" / "extras.skops"
    original = path.read_bytes()
    try:
        data = bytearray(original)
        data[len(data) // 3] ^= 0x01
        path.write_bytes(bytes(data))
        p = make_video(tmp_path / "t.mp4", "real", 5)
        with p.open("rb") as f:
            r = client.post(
                "/v1/analyze", headers=U, files={"file": ("t.mp4", f, "video/mp4")}
            )
        assert r.status_code == 500 and "integrity" in r.text
    finally:
        path.write_bytes(original)


def test_08_rigor_job_writes_intervals(client: TestClient, deps: Deps) -> None:
    j = run_job(client, "evaluate")
    r = j["result"]
    assert r["permutation"]["p_value"] <= 0.5 and r["ablation"]
    text = (deps.docs_dir / "EVALUATION.md").read_text()
    assert "Permutation test" in text and "Leave-one-group-out" in text
    f = r["faithfulness"]
    assert f["mean_conf_drop_top_shap"] > f["mean_conf_drop_random"]
    assert "Faithfulness" in text
    assert "False positive" in (deps.docs_dir / "FAILURE_GALLERY.md").read_text()
    assert "Intended use" in (deps.docs_dir / "MODEL_CARD.md").read_text()
    gallery = (deps.docs_dir / "FAILURE_GALLERY.md").read_text()
    assert "real_" not in gallery and "fake_" not in gallery  # no file names leak


def test_08b_robustness_job_reports_auc_drop(client: TestClient, deps: Deps) -> None:
    r = run_job(client, "robustness", {"limit": 12})["result"]
    assert r["n"] >= 8 and len(r["rows"]) == 5
    assert all(row["auc"] == row["auc"] for row in r["rows"])  # not NaN
    assert "Robustness to re-encoding" in (deps.docs_dir / "EVALUATION.md").read_text()
    assert not list(deps.work_dir.glob("tl_robust_*"))  # temp copies removed


def test_09_promote_runs_quick_verify(client: TestClient) -> None:
    r = client.post("/v1/models/promote", headers=A, json={"version": "v0001"})
    assert r.status_code == 200 and all(c["ok"] for c in r.json()["checks"])
    assert client.post(
        "/v1/models/promote", headers=A, json={"version": "v9999"}
    ).status_code in {404, 409}
    assert (
        client.post(
            "/v1/models/promote", headers=U, json={"version": "v0001"}
        ).status_code
        == 403
    )


def test_10_batch_names_exact_duplicates_and_resume(
    client: TestClient, deps: Deps, tmp_path: Path
) -> None:
    td = deps.settings.test_dir
    names = [
        "Zeta Clip.MP4",
        "alpha (2).mp4",
        "Ünï cödé.mp4",
        "dup_a.mp4",
        "dup_b.mp4",
        "corrupt.mp4",
    ]
    src = make_video(tmp_path / "s.mp4", "real", 9)
    for n in names[:3]:
        shutil.copy(src, td / n)
    shutil.copy(src, td / "dup_a.mp4")
    shutil.copy(src, td / "dup_b.mp4")  # identical content, different name
    (td / "corrupt.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"junk" * 50)
    (td / ".DS_Store").write_bytes(b"x")
    j = run_job(client, "batch", {"folder": "testdata"})
    rep = j["result"]
    assert rep["valid"], rep["problems"]
    assert [i["name"] for i in rep["items"]] == sorted(names)
    assert [f["name"] for f in rep["failed"]] == ["corrupt.mp4"]
    by = {i["name"]: i["p_fake"] for i in rep["items"]}
    assert (
        by["dup_a.mp4"] == by["dup_b.mp4"] == by["Zeta Clip.MP4"]
    )  # same content, same score
    assert by["corrupt.mp4"] == deps.cfg.output.neutral
    csv_text = client.get("/v1/batch/csv", headers=A).text
    assert validate_predictions_csv(csv_text, sorted(names)) == []
    assert csv_text.splitlines()[0] == "filename,p_fake" and "Ünï cödé.mp4" in csv_text
    # resume: wipe the CSV, keep the partial file; the rerun must give the same bytes
    again = run_job(client, "batch", {"folder": "testdata"})
    assert (
        client.get("/v1/batch/csv", headers=A).text == csv_text
        and again["result"]["n"] == 6
    )
    assert client.get("/v1/batch/csv", headers=U).status_code == 403


def test_10b_cancel_then_resume_gives_the_same_csv(deps: Deps) -> None:
    from truthlens.jobs.handlers import batch_job
    from truthlens.jobs.runner import JobCancelled, JobContext

    out = deps.work_dir / "batch"
    reference = (out / "predictions.csv").read_text()
    (out / "partial_testdata.json").unlink()
    (out / "predictions.csv").unlink()
    (out / "predictions.valid").unlink()

    class CancelAfter(JobContext):
        calls = 0

        def progress(self, frac: float, message: str = "") -> None:
            type(self).calls += 1
            if type(self).calls >= 3:
                self.cancel_event.set()
            super().progress(frac, message)

    jid = deps.jobs.create("batch")
    with pytest.raises(JobCancelled):
        batch_job(deps, CancelAfter(jid, {"folder": "testdata"}, deps.jobs, 600))
    partial = json.loads((out / "partial_testdata.json").read_text())["results"]
    assert 0 < len(partial) < 6  # some work was saved
    assert not (out / "predictions.csv").exists()  # and no half-written CSV
    jid2 = deps.jobs.create("batch")
    report = batch_job(deps, JobContext(jid2, {"folder": "testdata"}, deps.jobs, 600))
    assert report["valid"] and (out / "predictions.csv").read_text() == reference


def test_11_reports_and_summary(client: TestClient) -> None:
    r = client.get("/v1/reports/evaluation", headers=U).json()
    assert "Data audit" in r["markdown"]
    assert client.get("/v1/reports/../../etc/passwd", headers=U).status_code in {
        404,
        422,
    }
    s = client.get("/v1/model-summary", headers=U).json()
    assert s["available"] and s["model_name"]


def test_12_excel_results_export(client: TestClient) -> None:
    import io
    import zipfile

    assert client.get("/v1/results/xlsx", headers=U).status_code == 403
    assert client.get("/v1/results/xlsx").status_code == 401
    r = client.get("/v1/results/xlsx", headers=A)
    assert r.status_code == 200
    assert "spreadsheetml" in r.headers["content-type"]
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        assert z.testzip() is None
        assert b"Model comparison" in z.read("xl/workbook.xml")
