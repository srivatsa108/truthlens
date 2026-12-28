"""An open site: anyone may analyse, only the key holder may administer."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from truthlens.api.main import create_app
from truthlens.api.security import AuthGuard, visitor_id
from truthlens.bootstrap import build_deps
from truthlens.config import Settings
from truthlens.errors import AuthRequired

ADMIN = "a" * 32


def test_without_a_key_you_are_a_user_and_the_key_makes_you_admin() -> None:
    guard = AuthGuard("", ADMIN, disabled=True)
    assert guard.role_for(None, "v") == "user"
    assert guard.role_for("", "v") == "user"
    assert guard.role_for(ADMIN, "v") == "admin"
    with pytest.raises(AuthRequired):
        guard.role_for("wrong", "v")


def test_admin_routes_are_closed_on_an_open_site(tmp_path: Path, cfg) -> None:
    settings = Settings(
        model_dir=tmp_path / "m", work_dir=tmp_path / "w", admin_key=ADMIN
    )
    app = create_app(build_deps(settings, cfg, autostart=False))
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/v1/me").json()["role"] == "user"
    assert client.get("/v1/folders").status_code == 403
    assert client.get("/v1/folders", headers={"X-API-Key": ADMIN}).status_code == 200


def test_limits_follow_the_connection_not_a_header_the_caller_writes() -> None:
    class Req:
        client = type("C", (), {"host": "8.8.8.8"})()
        headers = {"x-visitor": "203.0.113.9", "x-forwarded-for": "203.0.113.9"}

    assert visitor_id(Req()) == "8.8.8.8"
