"""Light mode needs a real Streamlit theme, or built-in controls stay dark."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_has_both_a_light_and_a_dark_theme() -> None:
    theme = tomllib.loads((ROOT / ".streamlit/config.toml").read_text())["theme"]
    assert "base" not in theme  # a fixed base pins every control to one mode
    for mode in ("light", "dark"):
        assert {"backgroundColor", "secondaryBackgroundColor", "textColor"} <= set(
            theme[mode]
        )


def test_colours_are_chosen_in_the_browser_not_in_python() -> None:
    """Switching theme does not rerun Python, so Python must not pick colours."""
    ui = {
        f: (ROOT / "ui" / f).read_text() for f in ("app.py", "common.py", "hero3d.py")
    }
    for name, source in ui.items():
        assert "st.context.theme" not in source, name
    assert "light-dark(" in ui["common.py"] and "light-dark(" in ui["hero3d.py"]
    assert "color-scheme:" not in ui["common.py"]  # Streamlit owns it
