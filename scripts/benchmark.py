"""An honest, repeatable test for AI-video detectors.

The videos are a fixed list of links (benchmark/links.csv): AI videos from generators
TruthLens never trained on, and camera footage collected before today's generators.
Each video is downloaded, scored and deleted before the next one, so the whole test needs
no more disk than one video. It reports false alarms on real videos as well as misses.

  python scripts/benchmark.py run                        # test TruthLens
  python scripts/benchmark.py run --name mine --command "python mine.py {video}"
  python scripts/benchmark.py summary --name mine

A --command detector gets the path of one video and must print, as its last line, the
probability from 0 to 1 that the video is AI-made. See benchmark/README.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shlex
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sklearn.metrics import roc_auc_score

from truthlens.ingest.fetch_url import fetch

LINKS = Path(__file__).resolve().parents[1] / "benchmark" / "links.csv"
OUT = Path("work/benchmark")
FIELDS = ["url", "label", "source", "p_fake", "verdict", "error"]
MAX_BYTES = 80 * 1024 * 1024
LOW, HIGH = 0.35, 0.65  # the same bands for every detector
Link = tuple[str, int, str]  # url, 1 if AI, source
Check = Callable[[str], tuple[float, str]]

# AI-made collections with one file per link. None of them was used in training.
AI_SETS = {
    "wan2.1-14b": ("NZC415/wan2.1_t2v_14b_2k", ""),
    "cogvideox": ("ucfzl/camvid-generated-videos", ""),
    "distilled-t2v": ("hffordata/t2v-distill-benchmark", ""),
    "minimax": ("wcxhimself/KIVI-Generated-Videos", "videos/minimax"),
    "kling": ("yqi19/kling_generated_videos", ""),
    "step-video": ("stepfun-ai/Step-Video-T2V-Eval", ""),
}
# Camera footage, gathered years before today's video generators.
REAL_SETS = {
    "charades": ("jinyoungkim/Charades", "videos/"),
    "activitynet": ("tlong132/activitynet_trimmed", "train/"),
}


def _json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "TruthLens"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=60) as res:  # noqa: S310 - fixed https host
        return json.load(res)


def set_links(
    sets: dict[str, tuple[str, str]], label: int, per_set: int, rng: random.Random
) -> list[Link]:
    out: list[Link] = []
    for source, (repo, prefix) in sets.items():
        info = _json(f"https://huggingface.co/api/datasets/{repo}")
        files = sorted(
            f["rfilename"]
            for f in info["siblings"]
            if f["rfilename"].lower().endswith((".mp4", ".webm", ".mov"))
            and f["rfilename"].startswith(prefix)
        )
        # pinned to one revision, so the video behind a link cannot change
        base = f"https://huggingface.co/datasets/{repo}/resolve/{info['sha']}/"
        for name in rng.sample(files, min(per_set, len(files))):
            out.append((base + urllib.parse.quote(name), label, source))
    return out


def read_links(path: Path) -> list[Link]:
    with path.open(newline="") as f:
        return [(u, int(y), s) for u, y, s in csv.reader(f)]


def run(
    links: list[Link], out: Path, check: Callable[[str], tuple[float, str]]
) -> None:
    """Score each link not already in `out`, writing every answer as it arrives."""
    done = set()
    if out.exists():
        with out.open(newline="") as f:
            done = {r["url"] for r in csv.DictReader(f)}
    new = not out.exists()
    with out.open("a", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        for url, label, source in links:
            if url in done:
                continue
            row: dict[str, Any] = {"url": url, "label": label, "source": source}
            try:
                p, verdict = check(url)
                row |= {"p_fake": round(p, 6), "verdict": verdict}
            except Exception as exc:  # one bad link must not stop the run
                row |= {
                    "verdict": "error",
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                }
            writer.writerow(row)
            f.flush()


def _share(rows: list[dict[str, str]], verdict: str) -> float | None:
    return (
        round(sum(r["verdict"] == verdict for r in rows) / len(rows), 3)
        if rows
        else None
    )


def summarise(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    ok = [r for r in rows if r["verdict"] != "error"]
    all_real = [r for r in ok if r["label"] == "0"]
    out: dict[str, dict[str, Any]] = {}
    for name in ["all", *sorted({r["source"] for r in rows})]:
        part = [r for r in rows if name in ("all", r["source"])]
        scored = [r for r in part if r["verdict"] != "error"]
        real = [r for r in scored if r["label"] == "0"]
        ai = [r for r in scored if r["label"] == "1"]
        # one generator has no real videos of its own: rank it against all of them
        against = all_real if ai else []
        auc = None
        if ai and against:
            labels = [1] * len(ai) + [0] * len(against)
            scores = [float(r["p_fake"]) for r in ai + against]
            auc = round(float(roc_auc_score(labels, scores)), 3)
        out[name] = {
            "real": len(real),
            "ai": len(ai),
            "failed": len(part) - len(scored),
            "false_alarms": _share(real, "likely AI"),
            "caught": _share(ai, "likely AI"),
            "missed": _share(ai, "likely real"),
            "uncertain": _share(scored, "uncertain"),
            "auc": auc,
        }
    return out


def report(summary: dict[str, dict[str, Any]]) -> str:
    """A Markdown table that can be pasted as it is."""
    head = [
        "Source", "Real", "AI", "Failed", "Real called AI", "AI called AI",
        "AI called real", "Uncertain", "AUC",
    ]  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for name, s in summary.items():
        cells = [name, str(s["real"]), str(s["ai"]), str(s["failed"])]
        for key in ("false_alarms", "caught", "missed", "uncertain"):
            cells.append("-" if s[key] is None else f"{s[key]:.0%}")
        cells.append("-" if s["auc"] is None else f"{s['auc']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    total = summary["all"]
    if not total["real"]:
        lines.append("\nNo real videos were scored: false alarms are unknown.")
    if not total["ai"]:
        lines.append("\nNo AI videos were scored: what it catches is unknown.")
    return "\n".join(lines)


def command_detector(command: str) -> Callable[[Path], tuple[float, str]]:
    """Wrap any program that prints the probability that a video is AI-made."""
    words = shlex.split(command)

    def detect(video: Path) -> tuple[float, str]:
        args = [w.replace("{video}", str(video)) for w in words]
        if args == words:
            args.append(str(video))
        done = subprocess.run(  # noqa: S603 - the user's own detector, no shell
            args, capture_output=True, text=True, timeout=900, check=True
        )
        lines = done.stdout.split()
        p = float(lines[-1]) if lines else float("nan")
        if not 0 <= p <= 1:
            raise ValueError(f"not a probability from 0 to 1: {lines[-1:]}")
        return p, "likely real" if p < LOW else "likely AI" if p > HIGH else "uncertain"

    return detect


def _truthlens() -> Callable[[Path], tuple[float, str]]:
    from truthlens.bootstrap import build_deps

    service = build_deps(autostart=False).service()

    def detect(video: Path) -> tuple[float, str]:
        result = service.analyze(video)
        return float(result["p_fake"]), str(result["verdict"])

    return detect


def by_link(detect: Callable[[Path], tuple[float, str]]) -> Check:
    def check(url: str) -> tuple[float, str]:
        time.sleep(0.2)  # be gentle with the host
        with tempfile.TemporaryDirectory() as tmp:  # gone as soon as it is scored
            path = Path(tmp) / "video.mp4"
            fetch(url, path, MAX_BYTES)
            return detect(path)

    return check


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["gather", "run", "summary"])
    ap.add_argument("--name", default="truthlens", help="name of the detector tested")
    ap.add_argument("--command", help="another detector; {video} is the file")
    ap.add_argument("--limit", type=int, help="only the first N links, for a try-out")
    ap.add_argument("--per-ai-set", type=int, default=200)
    ap.add_argument("--per-real-set", type=int, default=600)
    args = ap.parse_args()
    if args.step == "gather":  # only to make a new version of the published list
        rng = random.Random(0)  # noqa: S311 - a repeatable sample, not a secret
        links = set_links(AI_SETS, 1, args.per_ai_set, rng)
        links += set_links(REAL_SETS, 0, args.per_real_set, rng)
        rng.shuffle(links)  # so a part-finished run still covers every source
        LINKS.parent.mkdir(exist_ok=True)
        with LINKS.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(links)
        print(f"{len(links)} links written to {LINKS}")
        return
    if args.command and args.name == "truthlens":
        ap.error("give your detector its own --name")
    results = OUT / f"{args.name}.csv"
    if args.step == "run":
        OUT.mkdir(parents=True, exist_ok=True)
        detect = command_detector(args.command) if args.command else _truthlens()
        run(read_links(LINKS)[: args.limit], results, by_link(detect))
    with results.open(newline="") as f:
        print(report(summarise(list(csv.DictReader(f)))))


if __name__ == "__main__":
    main()
