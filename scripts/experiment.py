"""Compare one change at a time on the development sets (see docs/PLAN.md).

Usage: python scripts/experiment.py base|native|wider
Results go to work/exp/<arm>.json. The arm's frame cache is deleted afterwards.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np

from truthlens.cnnrnn.data import Item, collect, holdout, prepare
from truthlens.cnnrnn.evaluate import fit_platt
from truthlens.cnnrnn.model import TraceNet
from truthlens.cnnrnn.train import TrainConfig, predict_logits, train
from truthlens.modeling.cv import safe_auc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "external"
BENCH = DATA / "genbuster-bench"
SIZE_OF_SAMPLE = 6000


def sample(items: list[Item], n: int, seed: int = 0) -> list[Item]:
    """About n videos, keeping each (label, source) share."""
    rng = random.Random(seed)  # noqa: S311 - a repeatable sample, not a secret
    share = min(1.0, n / len(items))
    out: list[Item] = []
    for key in sorted({(i.label, i.source) for i in items}):
        group = [i for i in items if (i.label, i.source) == key]
        out += rng.sample(group, round(share * len(group)))
    return out


def dev_sets() -> dict[str, list[Item]]:
    # Every other real video; the rest are kept for the one frozen test.
    reals = [i for i in collect(BENCH / "id") if i.label == 0][::2]
    return {
        "other_collection": collect(DATA / "deepaction"),
        "unseen_generators": collect(BENCH / "ood") + reals,
        "newest_generators": collect(BENCH / "wild") + reals,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=["base", "native", "wider"])
    arm = ap.parse_args().arm
    out = ROOT / "work" / "exp"
    cache = out / f"frames_{arm}"
    native = arm == "native"

    genbuster = collect(DATA / "genbuster-train")
    if arm == "wider":  # same number of videos, more generators
        chosen = sample(genbuster, SIZE_OF_SAMPLE // 2)
        chosen += sample(collect(DATA / "genvideo"), SIZE_OF_SAMPLE // 2)
    else:
        chosen = sample(genbuster, SIZE_OF_SAMPLE)
    items, files, failed = prepare(chosen, cache, native=native)
    print(f"{arm}: {len(items)} training videos, {len(failed)} unreadable", flush=True)
    tr, va = holdout(items)
    pick = [([items[i] for i in ix], [files[i] for i in ix]) for ix in (tr, va)]

    model = train(
        TraceNet(),
        pick[0],
        pick[1],
        out / f"{arm}.pt",
        TrainConfig(epochs=(8, 4, 6), patience=4),
        log=lambda line: print(line, flush=True),
    )
    platt = fit_platt(
        predict_logits(model, pick[1][1]), np.array([i.label for i in pick[1][0]])
    )

    results: dict[str, dict[str, float]] = {}
    for name, wanted in dev_sets().items():
        its, fs, _ = prepare(wanted, cache, native=native)
        y = np.array([i.label for i in its])
        p = platt(predict_logits(model, fs))
        results[name] = {
            "videos": len(its),
            "auc": float(safe_auc(y, p)),
            "ai_caught": float((p[y == 1] >= 0.5).mean()),
            "real_flagged": float((p[y == 0] >= 0.5).mean()),
        }
        print(name, json.dumps(results[name]), flush=True)
    (out / f"{arm}.json").write_text(
        json.dumps({"platt": [platt.a, platt.b], "results": results}, indent=2)
    )
    shutil.rmtree(cache)


if __name__ == "__main__":
    main()
