"""UI smoke tests with Streamlit's AppTest (no browser)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


def _closed_port() -> int:
    import socket

    with socket.socket() as sock:  # find a port that is certainly closed
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_app_asks_for_a_key_and_shows_no_pages_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRUTHLENS_API_URL", f"http://127.0.0.1:{_closed_port()}")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("API key" in i.value for i in at.info)
    assert not at.sidebar.radio


def test_key_box_is_a_password_input_and_never_prefilled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRUTHLENS_API_URL", f"http://127.0.0.1:{_closed_port()}")
    at = AppTest.from_file(APP, default_timeout=30).run()
    box = at.sidebar.text_input[0]
    assert int(box.proto.type) == 1  # PASSWORD
    assert box.value == ""


def test_unreachable_api_gives_a_clean_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRUTHLENS_API_URL", f"http://127.0.0.1:{_closed_port()}")
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.sidebar.text_input[0].set_value("anything").run()
    assert not at.exception
    assert any("Cannot reach" in e.value for e in at.sidebar.error)


def test_admin_pages_are_listed_only_for_admins() -> None:
    src = Path(APP).read_text()
    assert '"Admin": _admin_hub' in src.split("ADMIN_PAGES = {")[1].split("}")[0]
    assert 'ADMIN_PAGES if role == "admin"' in src
