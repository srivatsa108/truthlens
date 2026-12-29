import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("link_test", Path("scripts/link_test.py"))
assert spec and spec.loader
link_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(link_test)


def row(source: str, label: int, p: float, verdict: str) -> dict[str, str]:
    return {"source": source, "label": str(label), "p_fake": str(p), "verdict": verdict}


def test_summary_counts_errors_apart_from_verdicts() -> None:
    rows = [
        row("cam", 0, 0.1, "likely real"),
        row("cam", 0, 0.9, "likely AI"),
        row("gen", 1, 0.8, "likely AI"),
        row("gen", 1, 0.5, "uncertain"),
        {"source": "gen", "label": "1", "p_fake": "", "verdict": "error"},
    ]
    s = link_test.summarise(rows)
    assert s["all"]["scored"] == 4 and s["all"]["failed"] == 1
    assert s["all"]["called_wrong"] == 1 and s["all"]["uncertain"] == 1
    assert s["all"]["auc"] == 0.5  # 2 of the 4 real/AI pairs are in order
    assert s["cam"]["auc"] is None and s["cam"]["called_wrong"] == 1


def test_finished_links_are_not_fetched_again(tmp_path: Path) -> None:
    out = tmp_path / "results.csv"
    calls: list[str] = []

    def check(url: str) -> tuple[float, str]:
        calls.append(url)
        return 0.2, "likely real"

    links = [
        ("https://a.example/1.mp4", 0, "cam"),
        ("https://a.example/2.mp4", 0, "cam"),
    ]
    link_test.run(links[:1], out, check)
    link_test.run(links, out, check)
    assert calls == [u for u, _, _ in links]
