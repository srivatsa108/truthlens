import importlib.util
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("benchmark", Path("scripts/benchmark.py"))
assert spec and spec.loader
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def row(source: str, label: int, p: float, verdict: str) -> dict[str, str]:
    return {"source": source, "label": str(label), "p_fake": str(p), "verdict": verdict}


ROWS = [
    row("cam", 0, 0.1, "likely real"),
    row("cam", 0, 0.9, "likely AI"),
    row("gen", 1, 0.8, "likely AI"),
    row("gen", 1, 0.5, "uncertain"),
    {"source": "gen", "label": "1", "p_fake": "", "verdict": "error"},
]


def test_summary_reports_false_alarms_and_misses_apart() -> None:
    s = benchmark.summarise(ROWS)
    assert s["all"]["real"] == 2 and s["all"]["ai"] == 2 and s["all"]["failed"] == 1
    assert s["all"]["false_alarms"] == 0.5
    assert s["all"]["missed"] == 0.0 and s["all"]["caught"] == 0.5
    assert s["all"]["auc"] == 0.5  # 2 of the 4 real/AI pairs are in order


def test_each_generator_is_ranked_against_all_the_real_videos() -> None:
    s = benchmark.summarise(ROWS)
    assert s["gen"]["auc"] == 0.5 and s["gen"]["false_alarms"] is None
    assert s["cam"]["auc"] is None and s["cam"]["missed"] is None


def test_report_says_so_when_one_side_was_not_tested() -> None:
    text = benchmark.report(benchmark.summarise(ROWS[2:]))
    assert "No real videos were scored" in text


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
    benchmark.run(links[:1], out, check)
    benchmark.run(links, out, check)
    assert calls == [u for u, _, _ in links]


def test_any_program_can_be_the_detector(tmp_path: Path) -> None:
    video = tmp_path / "a video.mp4"
    video.write_bytes(b"123456789")
    script = tmp_path / "det.py"
    script.write_text(
        "import pathlib, sys\nprint('loading')\n"
        "print(len(pathlib.Path(sys.argv[1]).read_bytes()) / 10)\n"
    )
    detect = benchmark.command_detector(f"{sys.executable} {script} {{video}}")
    assert detect(video) == (0.9, "likely AI")


@pytest.mark.parametrize("printed", ["nan", "1.5", "fake"])
def test_a_detector_must_print_a_probability(tmp_path: Path, printed: str) -> None:
    detect = benchmark.command_detector(f"{sys.executable} -c \"print('{printed}')\"")
    with pytest.raises(ValueError):
        detect(tmp_path / "v.mp4")


def test_the_published_link_list_is_usable() -> None:
    links = benchmark.read_links(benchmark.LINKS)
    urls = [u for u, _, _ in links]
    assert len(set(urls)) == len(urls)
    assert sum(y == 0 for _, y, _ in links) >= 500
    assert sum(y == 1 for _, y, _ in links) >= 500
    # a moving "main" would let the files under the test change
    assert all("/resolve/" in u and "/resolve/main/" not in u for u in urls)
