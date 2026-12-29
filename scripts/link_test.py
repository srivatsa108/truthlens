"""Measure the model on videos that are only ever links.

Each video is downloaded by the same guarded code the website uses, scored, and deleted
before the next one, so thousands of videos need no more disk than one.

  python scripts/link_test.py gather          # write work/links/links.csv
  python scripts/link_test.py run             # score every link not yet scored
  python scripts/link_test.py summary
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sklearn.metrics import roc_auc_score

from truthlens.ingest.fetch_url import fetch

OUT = Path("work/links")
FIELDS = ["url", "label", "source", "p_fake", "verdict", "error"]
MAX_BYTES = 80 * 1024 * 1024
Link = tuple[str, int, str]  # url, 1 if AI, source

# AI-made collections with one file per link. None of them was used in training.
AI_SETS = {
    "wan2.1-14b": ("NZC415/wan2.1_t2v_14b_2k", ""),
    "cogvideox": ("ucfzl/camvid-generated-videos", ""),
    "distilled-t2v": ("hffordata/t2v-distill-benchmark", ""),
    "minimax": ("wcxhimself/KIVI-Generated-Videos", "videos/minimax"),
    "kling": ("yqi19/kling_generated_videos", ""),
    "step-video": ("stepfun-ai/Step-Video-T2V-Eval", ""),
}
# Camera footage: Wikimedia Commons uploads from before today's video generators.
REAL_TOPICS = ["street", "people", "animals", "nature", "sport", "music performance",
               "cooking", "traffic", "speech", "wildlife", "city", "train"]  # fmt: skip
NOT_CAMERA = ("animat", "simulat", "render", "visuali", "diagram", "screen", "game")


def _json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "TruthLens"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=60) as res:  # noqa: S310 - fixed https hosts
        return json.load(res)


def ai_links(per_set: int, rng: random.Random) -> list[Link]:
    out: list[Link] = []
    for source, (repo, prefix) in AI_SETS.items():
        info = _json(f"https://huggingface.co/api/datasets/{repo}")
        files = sorted(
            f["rfilename"]
            for f in info["siblings"]
            if f["rfilename"].lower().endswith((".mp4", ".webm", ".mov"))
            and f["rfilename"].startswith(prefix)
        )
        base = f"https://huggingface.co/datasets/{repo}/resolve/main/"
        for name in rng.sample(files, min(per_set, len(files))):
            out.append((base + urllib.parse.quote(name), 1, source))
    return out


def real_links(total: int, rng: random.Random) -> list[Link]:
    seen: dict[str, None] = {}
    for topic in REAL_TOPICS:
        query = urllib.parse.urlencode(
            {
                "action": "query", "format": "json", "generator": "search",
                "gsrsearch": f"filetype:video {topic}", "gsrnamespace": 6, "gsrlimit": 500,
                "prop": "imageinfo", "iiprop": "url|size|timestamp",
            }
        )  # fmt: skip
        pages = _json(f"https://commons.wikimedia.org/w/api.php?{query}")
        for page in pages.get("query", {}).get("pages", {}).values():
            for info in page.get("imageinfo", []):
                title = page["title"].lower()
                if (
                    info["timestamp"] < "2022"
                    and 200_000 < info["size"] < MAX_BYTES
                    and not any(word in title for word in NOT_CAMERA)
                ):
                    seen[info["url"]] = None
        time.sleep(1)
    urls = rng.sample(sorted(seen), min(total, len(seen)))
    return [(u, 0, "commons-camera") for u in urls]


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


def summarise(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in ["all", *sorted({r["source"] for r in rows})]:
        part = [r for r in rows if name in ("all", r["source"])]
        ok = [r for r in part if r["verdict"] != "error"]
        labels = [int(r["label"]) for r in ok]
        scores = [float(r["p_fake"]) for r in ok]
        wrong = {0: "likely AI", 1: "likely real"}
        out[name] = {
            "scored": len(ok),
            "failed": len(part) - len(ok),
            "called_wrong": sum(r["verdict"] == wrong[int(r["label"])] for r in ok),
            "uncertain": sum(r["verdict"] == "uncertain" for r in ok),
            "mean_score": round(sum(scores) / len(scores), 3) if scores else None,
            "auc": round(float(roc_auc_score(labels, scores)), 3)
            if len(set(labels)) == 2
            else None,
        }
    return out


def _checker() -> Callable[[str], tuple[float, str]]:
    from truthlens.bootstrap import build_deps

    service = build_deps(autostart=False).service()

    def check(url: str) -> tuple[float, str]:
        with tempfile.TemporaryDirectory() as tmp:  # gone as soon as it is scored
            path = Path(tmp) / "video.mp4"
            fetch(url, path, MAX_BYTES)
            result = service.analyze(path)
        return float(result["p_fake"]), str(result["verdict"])

    return check


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["gather", "run", "summary"])
    ap.add_argument("--per-ai-set", type=int, default=200)
    ap.add_argument("--real", type=int, default=1000)
    args = ap.parse_args()
    links_file, results = OUT / "links.csv", OUT / "results.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "gather":
        rng = random.Random(0)  # noqa: S311 - a repeatable sample, not a secret
        links = ai_links(args.per_ai_set, rng) + real_links(args.real, rng)
        rng.shuffle(links)  # so a part-finished run still covers every source
        with links_file.open("w", newline="") as f:
            csv.writer(f).writerows(links)
        print(f"{len(links)} links written to {links_file}")
        return
    if args.step == "run":
        with links_file.open(newline="") as f:
            links = [(u, int(y), s) for u, y, s in csv.reader(f)]
        check = _checker()

        def polite(url: str) -> tuple[float, str]:
            # Wikimedia asks automated readers to go slowly and answers 429 if not.
            time.sleep(15 if "upload.wikimedia.org" in url else 0.5)
            return check(url)

        run(links, results, polite)
    with results.open(newline="") as f:
        print(json.dumps(summarise(list(csv.DictReader(f))), indent=2))


if __name__ == "__main__":
    main()
