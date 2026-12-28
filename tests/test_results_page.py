"""The Results page renders a training report, and says so when there is none."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

SCRIPT = """
from pathlib import Path
from ui.views import results
results.REPORT = Path({path!r})
results.render()
"""


def _run(path: Path) -> AppTest:
    return AppTest.from_string(SCRIPT.format(path=str(path))).run(timeout=30)


def test_shows_each_test_set_with_both_matrices(tmp_path: Path) -> None:
    result = {
        "accuracy": 0.75,
        "precision": 0.8,
        "recall": 0.7,
        "f1": 0.746,
        "auc": None,
        "brier": 0.185,
        "confusion": [[8, 2], [3, 7]],
        "verdicts": [[7, 2, 1], [2, 2, 6]],
        "sources": {"sora": {"n": 10, "correct": 0.7}},
        "note": "real videos borrowed from the first test set",
    }
    report = tmp_path / "tracenet.json"
    report.write_text(
        json.dumps({"train_videos": 100, "results": {"unseen_generators": result}})
    )
    app = _run(report)
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Generators never seen in training"]
    assert len(app.table) == 2
    shown = {m.label: m.value for m in app.metric}
    assert shown["Accuracy"] == "75.0%" and shown["ROC-AUC"] == "n/a"
    assert shown["Brier score"] == "0.185" and len(shown) == 16
    assert "Recall:** Share of AI videos" in " ".join(m.value for m in app.markdown)


def test_without_a_report_it_says_how_to_make_one(tmp_path: Path) -> None:
    app = _run(tmp_path / "missing.json")
    assert not app.exception and "train_cnn_rnn" in app.info[0].value
