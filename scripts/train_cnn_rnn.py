"""Train TraceNet from random weights and report confusion matrices.

Usage (after scripts/get_datasets.py):
  python scripts/train_cnn_rnn.py --train ../external/genbuster-train \
    --train ../external/genvideo \
    --test new_videos=../external/genbuster-bench/id \
    --test unseen_generators=../external/genbuster-bench/ood \
    --test newest_generators=../external/genbuster-bench/wild \
    --test other_collection=../external/deepaction

Add --evaluate-only to score the saved model in --out again without training.
Add --supplied DIR (original_videos/, fake_reels/) to test on those videos too.
A test folder with only AI videos is scored together with the real videos of the first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from truthlens.cnnrnn.artifact import save_tracenet
from truthlens.cnnrnn.data import Item, collect, collect_supplied, holdout, prepare
from truthlens.cnnrnn.evaluate import Platt, by_source, fit_platt, plot, report
from truthlens.cnnrnn.model import TraceNet
from truthlens.cnnrnn.train import TrainConfig, device, predict_logits, train
from truthlens.config import Settings, load_config
from truthlens.modeling.cv import safe_auc
from truthlens.modeling.store import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
Videos = tuple[list[Item], list[Path]]


def _interval(y: NDArray[np.int_], p: NDArray[np.float64]) -> list[float]:
    """95% bootstrap interval of the AUC."""
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            draws.append(safe_auc(y[i], p[i]))
    return [float(np.quantile(draws, q)) for q in (0.025, 0.975)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--train", type=Path, required=True, action="append",
        help="folder with real/ and ai/ inside; repeat for several datasets",
    )  # fmt: skip
    ap.add_argument("--test", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--supplied", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "work" / "cnn_rnn")
    ap.add_argument("--epochs", type=int, nargs=3, default=(20, 8, 12))
    ap.add_argument("--no-register", action="store_true", help="leave the app as is")
    ap.add_argument("--evaluate-only", action="store_true", help="no training")
    args = ap.parse_args(argv)

    def ready(items: list[Item], name: str) -> Videos:
        kept, files, failed = prepare(items, args.out / "frames")
        print(f"{name}: {len(kept)} videos, {len(failed)} unreadable", flush=True)
        return kept, files

    items, files = ready(
        [i for root in args.train for i in collect(root)], "training data"
    )
    try:
        tr, va = holdout(items)
    except ValueError as exc:
        print(exc)
        return 1
    pick = [([items[i] for i in ix], [files[i] for i in ix]) for ix in (tr, va)]
    tests = {}
    for spec in args.test:
        name, _, folder = spec.partition("=")
        tests[name] = ready(collect(Path(folder)), name)
    if args.supplied:
        tests["supplied"] = ready(collect_supplied(args.supplied), "supplied")

    if args.evaluate_only:
        saved = json.loads((args.out / "report.json").read_text())
        model = TraceNet(**saved["config"])
        model.load_state_dict(
            torch.load(args.out / "model.pt", map_location="cpu", weights_only=True)
        )
        model.to(device())
        platt = Platt(*saved["platt"])
    else:
        model = train(
            TraceNet(),
            pick[0],
            pick[1],
            args.out / "checkpoint.pt",
            TrainConfig(epochs=tuple(args.epochs)),
            log=lambda line: print(line, flush=True),
        )
        platt = fit_platt(
            predict_logits(model, pick[1][1]), np.array([it.label for it in pick[1][0]])
        )
    cfg = load_config(ROOT / "config" / "truthlens.toml")

    reals: Videos = ([], [])
    results = {}
    scores = {}
    for name, (its, fs) in {"validation": pick[1], **tests}.items():
        if not its:
            continue
        note = ""
        if name != "validation" and not reals[0]:
            reals = (
                [it for it in its if it.label == 0],
                [f for it, f in zip(its, fs, strict=True) if it.label == 0],
            )
        if all(it.label == 1 for it in its):
            its, fs = its + reals[0], fs + reals[1]
            note = "real videos borrowed from the first test set"
        y = np.array([it.label for it in its])
        p = platt(predict_logits(model, fs))
        scores[name] = (y, p)
        results[name] = report(y, p, cfg.verdict.low, cfg.verdict.high)
        results[name]["sources"] = by_source(its, p)
        results[name]["note"] = note
        plot(results[name], name, args.out / f"confusion_{name}.png")
        print(name, json.dumps(results[name]), flush=True)

    torch.save(model.state_dict(), args.out / "model.pt")
    meta = {
        "config": model.config,
        "platt": [platt.a, platt.b],
        "train_videos": len(tr),
        "results": results,
    }
    (args.out / "report.json").write_text(json.dumps(meta, indent=2))
    if "new_videos" in results:
        report_dir = ROOT / "reports"
        report_dir.mkdir(exist_ok=True)
        (report_dir / "tracenet.json").write_text(json.dumps(meta, indent=2))
        for name in results:
            shutil.copyfile(
                args.out / f"confusion_{name}.png",
                report_dir / f"tracenet_confusion_{name}.png",
            )
        if not (args.no_register or args.evaluate_only):
            y, p = scores["new_videos"]
            registry = ModelRegistry(Settings().model_dir)
            version = save_tracenet(
                registry,
                model.cpu(),
                {
                    "model_name": "TraceNet",
                    "platt": [platt.a, platt.b],
                    "thresholds": {"low": cfg.verdict.low, "high": cfg.verdict.high},
                    "metrics": {
                        "nested_auc": {
                            "point": results["new_videos"]["auc"],
                            "ci95": _interval(y, p),
                        }
                    },
                    "n_videos": len(tr),
                    "n_groups": len({it.source for it in pick[0][0]}),
                    "selection_reason": (
                        "Our own network, trained from random weights. The AUC is on "
                        "new videos never used in training."
                    ),
                },
            )
            registry.set_current(version, "trained by scripts/train_cnn_rnn.py")
            print("registered as", version)
    print("saved to", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
