"""Site links, content credentials and the "was this right?" button."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.synth import make_video
from truthlens.api.main import create_app
from truthlens.bootstrap import build_deps
from truthlens.config import Settings
from truthlens.errors import UploadRejected
from truthlens.ingest import social
from truthlens.ingest.provenance import inspect, summarise


def test_only_listed_sites_go_to_the_site_downloader() -> None:
    for ok in (
        "https://www.youtube.com/watch?v=x",
        "https://youtu.be/x",
        "https://vimeo.com/1",
    ):
        assert social.is_site_link(ok), ok
    for no in (
        "https://youtube.com.evil.example/x",
        "https://evilyoutube.com/x",
        "http://127.0.0.1/x.mp4",
        "file:///etc/passwd",
        "https://user:pw@youtube.com/x",
        "https://youtube.com:8443/x",
    ):
        assert not social.is_site_link(no), no


def test_downloader_is_given_the_link_as_data_not_as_an_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    def fake(argv: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 1, b"", b"ERROR: nope")

    monkeypatch.setattr(social.subprocess, "run", fake)
    with pytest.raises(UploadRejected):
        social.fetch_site("https://youtu.be/x", tmp_path / "v", 1000)
    argv = seen[0]
    assert argv[-2:] == ["--", "https://youtu.be/x"]
    for flag in ("--no-playlist", "--ignore-config", "--max-filesize"):
        assert flag in argv


def test_plain_video_has_no_credentials(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    make_video(video, "real", seed=1)
    got = inspect(video)
    assert got["credentials"] is None
    assert got["ai_declared"] is False


def test_credentials_that_declare_ai_are_reported() -> None:
    store = {
        "active_manifest": "m",
        "validation_state": "Valid",
        "manifests": {
            "m": {
                "claim_generator_info": [{"name": "Sora"}],
                "signature_info": {"issuer": "OpenAI"},
                "assertions": [
                    {
                        "label": "c2pa.actions.v2",
                        "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"}]},
                    }
                ],
            }
        },
    }  # fmt: skip
    got = summarise(store)
    assert got["ai_declared"] is True
    assert got["credentials"] == {
        "made_with": "Sora",
        "signed_by": "OpenAI",
        "state": "Valid",
    }


def _client(tmp_path: Path, cfg) -> tuple[TestClient, Path]:
    settings = Settings(model_dir=tmp_path / "m", work_dir=tmp_path / "w")
    deps = build_deps(settings, cfg, autostart=False)
    return TestClient(create_app(deps), raise_server_exceptions=False), tmp_path / "w"


def test_feedback_keeps_the_answer_and_the_video_only_with_consent(
    tmp_path: Path, cfg
) -> None:
    client, work = _client(tmp_path, cfg)
    video = tmp_path / "v.mp4"
    make_video(video, "real", seed=1)
    data = {"answer": "ai", "verdict": "likely real", "p_fake": "0.1", "model": "v0001"}
    files = {"file": ("v.mp4", video.read_bytes(), "video/mp4")}
    assert client.post("/v1/feedback", data=data, files=files).status_code == 200
    assert not list((work / "feedback").glob("*.mp4"))  # no consent, no copy
    assert (
        client.post(
            "/v1/feedback", data={**data, "consent": "true"}, files=files
        ).status_code
        == 200
    )
    assert len(list((work / "feedback").glob("*.mp4"))) == 1
    rows = [
        json.loads(x)
        for x in (work / "feedback" / "answers.jsonl").read_text().splitlines()
    ]
    assert [r["answer"] for r in rows] == ["ai", "ai"]
    assert rows[0]["video"] is None and rows[1]["video"].endswith(".mp4")


def test_feedback_rejects_nonsense(tmp_path: Path, cfg) -> None:
    client, _ = _client(tmp_path, cfg)
    bad = {
        "answer": "maybe<script>",
        "verdict": "likely real",
        "p_fake": "0.1",
        "model": "v",
    }
    assert client.post("/v1/feedback", data=bad).status_code == 422
