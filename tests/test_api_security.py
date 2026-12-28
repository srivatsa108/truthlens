"""Auth, upload validation and hardening (OWASP-mapped acceptance tests)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ADMIN_KEY, USER_KEY
from truthlens.api.main import create_app
from truthlens.bootstrap import Deps
from truthlens.config import AppConfig, load_config
from truthlens.errors import AuthRequired, ConfigError
from truthlens.ingest.validator import (
    has_video_magic,
    safe_display_name,
    validate_upload,
)

U = {"X-API-Key": USER_KEY}
A = {"X-API-Key": ADMIN_KEY}


@pytest.fixture()
def client(deps: Deps) -> TestClient:
    return TestClient(create_app(deps), raise_server_exceptions=False)


def test_health_is_open_and_other_routes_need_a_key(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    for path in (
        "/v1/me",
        "/v1/folders",
        "/v1/config",
        "/v1/models",
        "/v1/reports/evaluation",
    ):
        assert client.get(path).status_code == 401, path


def test_wrong_key_rejected_and_no_default_credentials(client: TestClient) -> None:
    assert client.get("/v1/me", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/me", headers={"X-API-Key": ""}).status_code == 401


def test_roles(client: TestClient) -> None:
    assert client.get("/v1/me", headers=U).json()["role"] == "user"
    assert client.get("/v1/me", headers=A).json()["role"] == "admin"


def test_lockout_after_repeated_failures(deps: Deps) -> None:
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    codes = [
        c.get("/v1/me", headers={"X-API-Key": f"bad{i}"}).status_code for i in range(12)
    ]
    assert codes[0] == 401 and 429 in codes
    # a valid user is still served while an attacker is throttled
    assert c.get("/v1/me", headers=A).status_code == 200
    assert c.get("/v1/me", headers={"X-API-Key": "still-wrong"}).status_code == 429


def test_weak_or_duplicate_keys_are_rejected_at_startup() -> None:
    from pydantic import ValidationError

    from truthlens.config import Settings

    with pytest.raises(ValidationError):
        Settings(user_key="short", admin_key="a" * 40)
    with pytest.raises(ValidationError):
        Settings(user_key="k" * 40, admin_key="k" * 40)
    assert (
        Settings(user_key="", admin_key="a" * 40).user_key == ""
    )  # empty disables the role


def test_security_headers_and_no_server_banner(client: TestClient) -> None:
    r = client.get("/health")
    for h in (
        "x-content-type-options",
        "x-frame-options",
        "referrer-policy",
        "content-security-policy",
        "x-request-id",
    ):
        assert h in r.headers
    assert "uvicorn" not in r.headers.get("server", "").lower()


def test_errors_have_no_stack_trace(client: TestClient) -> None:
    r = client.get("/v1/jobs/not-a-valid-id", headers=A)
    assert r.status_code == 404
    assert "Traceback" not in r.text and 'File "' not in r.text
    r = client.post("/v1/jobs/audit", headers=A, json={"params": {"evil": 1}})
    assert r.status_code == 422 and "Traceback" not in r.text


def test_openapi_and_docs_are_not_exposed(client: TestClient) -> None:
    for p in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(p).status_code == 404


def test_upload_wrong_extension_and_magic(client: TestClient) -> None:
    r = client.post(
        "/v1/analyze",
        headers=U,
        files={"file": ("a.exe", io.BytesIO(b"x" * 100), "video/mp4")},
    )
    assert r.status_code == 400
    r = client.post(
        "/v1/analyze",
        headers=U,
        files={"file": ("a.mp4", io.BytesIO(b"not a video at all" * 10), "video/mp4")},
    )
    assert r.status_code == 400


def test_oversize_upload_rejected(deps: Deps, cfg: AppConfig) -> None:
    big = io.BytesIO(
        b"\x00\x00\x00\x18ftypmp42"
        + b"0" * (cfg.limits.max_upload_mb * 1024 * 1024 + 10)
    )
    c = TestClient(create_app(deps), raise_server_exceptions=False)
    r = c.post("/v1/analyze", headers=U, files={"file": ("big.mp4", big, "video/mp4")})
    assert r.status_code == 413


@pytest.mark.parametrize(
    "name",
    [
        "../../etc/passwd.mp4",
        "a/b.mp4",
        "..\\x.mp4",
        "a\x00.mp4",
        "",
        "x" * 300 + ".mp4",
    ],
)
def test_hostile_names_are_rejected(name: str, cfg: AppConfig) -> None:
    from truthlens.errors import UploadRejected

    with pytest.raises(UploadRejected):
        safe_display_name(name, cfg.limits.max_filename_len)


def test_path_traversal_name_never_used_as_path(
    client: TestClient, tmp_path: Path
) -> None:
    r = client.post(
        "/v1/analyze",
        headers=U,
        files={
            "file": (
                "../evil.mp4",
                io.BytesIO(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64),
                "video/mp4",
            )
        },
    )
    assert r.status_code == 400
    assert not (tmp_path.parent / "evil.mp4").exists()


def test_unicode_and_spaces_in_names_are_accepted(cfg: AppConfig) -> None:
    assert (
        safe_display_name("Clip número 1 (final).MP4", 255)
        == "Clip número 1 (final).MP4"
    )
    assert (
        validate_upload("Clip 1.mp4", b"\x00\x00\x00\x18ftypmp42", 100, cfg)
        == "Clip 1.mp4"
    )


def test_magic_bytes() -> None:
    assert has_video_magic(b"\x00\x00\x00\x18ftypmp42abcd")
    assert has_video_magic(b"\x1a\x45\xdf\xa3" + b"\x00" * 12)
    assert not has_video_magic(b"MZ\x90\x00" * 4)


def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "c.toml"
    bad.write_text("[limits]\nmax_upload_mb = 5\nsurprise = 1\n")
    with pytest.raises(ConfigError):
        load_config(bad)
    bad.write_text("[nonsense]\nx = 1\n")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_config_ranges_validated(tmp_path: Path) -> None:
    bad = tmp_path / "c.toml"
    bad.write_text("[verdict]\nlow = 0.8\nhigh = 0.2\n")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_env_override_changes_config(
    monkeypatch: pytest.MonkeyPatch, full_cfg: AppConfig
) -> None:
    monkeypatch.setenv("TRUTHLENS__VERDICT__LOW", "0.4")
    assert load_config(Path("config/truthlens.toml")).verdict.low == 0.4
    assert full_cfg.verdict.low == 0.35


def test_cors_is_an_allowlist(client: TestClient) -> None:
    r = client.options(
        "/health",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in r.headers


def test_no_shell_true_anywhere() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    for f in src.rglob("*.py"):
        text = f.read_text()
        assert "shell=True" not in text, f
        assert "pickle.load" not in text and "os.system" not in text, f


def test_ui_never_reads_a_key_from_the_environment() -> None:
    ui = Path(__file__).resolve().parents[1] / "ui"
    for f in ui.rglob("*.py"):
        t = f.read_text()
        for line in t.splitlines():
            if "environ" in line or "getenv" in line:
                assert not any(
                    w in line.upper() for w in ("KEY", "SECRET", "TOKEN", "PASSWORD")
                ), line


def test_settings_accept_plain_and_prefixed_path_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from truthlens.config import Settings

    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "plain data"))  # as in .env.example
    monkeypatch.setenv("TRUTHLENS_TEST_DIR", str(tmp_path / "prefixed"))
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (
        s.data_root == tmp_path / "plain data" and s.test_dir == tmp_path / "prefixed"
    )


def test_open_switch_serves_everyone_as_user_only() -> None:
    from truthlens.api.security import AuthGuard

    assert AuthGuard("u" * 32, "a" * 32, disabled=True).role_for(None, "c") == "user"
    guard = AuthGuard("u" * 32, "a" * 32)
    with pytest.raises(AuthRequired):
        guard.role_for(None, "c")
