"""The two promises in the README: the model stays small, and files stay on your machine."""

from __future__ import annotations

import ast
import socket
from pathlib import Path

import pytest

from tests.synth import make_video
from tests.test_tracenet_service import _manifest, _tiny
from truthlens.bootstrap import build_deps
from truthlens.cnnrnn.artifact import save_tracenet
from truthlens.cnnrnn.model import TraceNet
from truthlens.config import Settings
from truthlens.modeling.store import ModelRegistry

PACKAGE = Path("src/truthlens")
# The only two places allowed on the network: both fetch a link the user pasted.
MAY_CONNECT = {"ingest/fetch_url.py", "ingest/social.py"}
NETWORK = {
    "aiohttp", "boto3", "ftplib", "http.client", "httpx", "huggingface_hub",
    "requests", "smtplib", "socket", "urllib.request", "urllib3",
}  # fmt: skip


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
    return found


def test_the_model_stays_small() -> None:
    assert sum(p.numel() for p in TraceNet().parameters()) <= 1_200_000


def test_only_the_link_fetchers_can_use_the_network() -> None:
    users = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if _imports(path) & NETWORK
    }
    assert users <= MAY_CONNECT


def test_analysing_a_file_opens_no_connection(
    tmp_path: Path, cfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(model_dir=tmp_path / "models", work_dir=tmp_path / "work")
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    video = tmp_path / "clip.mp4"
    make_video(video, "real", seed=1)
    service = build_deps(settings, cfg, autostart=False).service()

    def refuse(*_args: object) -> None:
        raise AssertionError("analysing a file tried to connect")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, refuse)
    assert service.analyze(video)["verdict"]
