"""Fetching a video link: only public web addresses, only videos, only so large."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from truthlens.api.main import create_app
from truthlens.bootstrap import build_deps
from truthlens.config import Settings
from truthlens.errors import PayloadTooLarge, UploadRejected
from truthlens.ingest import fetch_url

MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 2000


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/clip.mp4")
            self.end_headers()
            return
        if self.path == "/inward":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data")
            self.end_headers()
            return
        body = {"/clip.mp4": MP4, "/page": b"<!DOCTYPE html><p>hi</p>"}.get(self.path)
        self.send_response(200 if body else 404)
        self.end_headers()
        self.wfile.write(body or b"")

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A local web server, treated as public for the length of one test."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    real = fetch_url.is_public
    monkeypatch.setattr(
        fetch_url, "is_public", lambda ip: ip == "127.0.0.1" or real(ip)
    )
    monkeypatch.setattr(fetch_url, "PORTS", {"http": server.server_port, "https": 443})
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.parametrize(
    "ip",
    ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1", "0.0.0.0",
     "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::", "224.0.0.1"],
)  # fmt: skip
def test_private_and_disguised_addresses_are_not_public(ip: str) -> None:
    assert not fetch_url.is_public(ip)


def test_ordinary_addresses_are_public() -> None:
    assert fetch_url.is_public("93.184.216.34")
    assert fetch_url.is_public("2606:2800:220:1:248:1893:25c8:1946")


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://example.com/a.mp4", "http://user:pw@example.com/a",
     "http://localhost/a.mp4", "http://127.0.0.1/a.mp4", "http://[::1]/a.mp4",
     "http://93.184.216.34:8000/a.mp4", "not a link", ""],
)  # fmt: skip
def test_unsafe_links_are_refused(url: str, tmp_path: Path) -> None:
    with pytest.raises(UploadRejected):
        fetch_url.fetch(url, tmp_path / "v", max_bytes=10_000)


def test_downloads_a_video_following_a_redirect(site: str, tmp_path: Path) -> None:
    fetch_url.fetch(f"{site}/moved", tmp_path / "v", max_bytes=10_000)
    assert (tmp_path / "v").read_bytes() == MP4


@pytest.mark.parametrize("path", ["/inward", "/page", "/missing"])
def test_refuses_what_is_not_a_reachable_video(
    site: str, tmp_path: Path, path: str
) -> None:
    with pytest.raises(UploadRejected):
        fetch_url.fetch(site + path, tmp_path / "v", max_bytes=10_000)


def test_stops_at_the_size_limit(site: str, tmp_path: Path) -> None:
    with pytest.raises(PayloadTooLarge):
        fetch_url.fetch(f"{site}/clip.mp4", tmp_path / "v", max_bytes=100)


def test_api_refuses_a_private_link(tmp_path: Path, cfg) -> None:
    settings = Settings(model_dir=tmp_path / "m", work_dir=tmp_path / "w")
    client = TestClient(create_app(build_deps(settings, cfg, autostart=False)))
    r = client.post("/v1/analyze-url", json={"url": "http://127.0.0.1/a.mp4"})
    assert r.status_code >= 400 and "public" in r.json()["error"]["message"]
