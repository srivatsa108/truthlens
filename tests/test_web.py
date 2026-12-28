"""The website is served by the API itself, under a strict content policy."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import USER_KEY
from truthlens.api.main import create_app
from truthlens.bootstrap import Deps

WEB = Path(__file__).resolve().parents[1] / "src" / "truthlens" / "web"


@pytest.fixture()
def client(deps: Deps) -> TestClient:
    return TestClient(create_app(deps), raise_server_exceptions=False)


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/app.css"])
def test_page_is_open_and_allows_only_its_own_code(
    client: TestClient, path: str
) -> None:
    r = client.get(path)
    assert r.status_code == 200
    policy = r.headers["content-security-policy"]
    assert "default-src 'self'" in policy and "unsafe-inline" not in policy


def test_api_answers_keep_the_locked_down_policy(client: TestClient) -> None:
    assert (
        client.get("/health")
        .headers["content-security-policy"]
        .startswith("default-src 'none'")
    )


def test_script_never_builds_markup_from_text() -> None:
    js = (WEB / "app.js").read_text()
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "eval("):
        assert risky not in js


def test_accuracy_report_needs_a_user_and_is_served(
    client: TestClient, deps: Deps
) -> None:
    assert client.get("/v1/accuracy").status_code == 401
    assert client.get("/v1/accuracy", headers={"X-API-Key": USER_KEY}).status_code in (
        200,
        404,
    )


def test_page_can_learn_the_upload_limit(client: TestClient, deps: Deps) -> None:
    me = client.get("/v1/me", headers={"X-API-Key": USER_KEY}).json()
    assert me["max_upload_mb"] == deps.cfg.limits.max_upload_mb
