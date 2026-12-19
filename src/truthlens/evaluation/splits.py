"""The one evaluation every model is scored on: fixed held-out sources + rotation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.frames import source_group
from truthlens.domain.interfaces import LabeledVideo
from truthlens.modeling.cv import mean_std, safe_auc

# Whole sources held out in advance. Never trained on, never tuned on.
TEST_SOURCES = frozenset({"real:standup_harshgujral", "ai:alvaya", "ai:thomas"})

Idx = NDArray[np.int_]


def sources_of(items: list[LabeledVideo]) -> list[str]:
    return [source_group(i.name, i.label) for i in items]


def labels_of(items: list[LabeledVideo]) -> NDArray[np.int_]:
    return np.array([i.label for i in items], dtype=int)


def heldout_split(items: list[LabeledVideo]) -> tuple[Idx, Idx]:
    """(train, test) indices: the test side is exactly the TEST_SOURCES videos."""
    src = sources_of(items)
    test = np.array([k for k, s in enumerate(src) if s in TEST_SOURCES], dtype=int)
    train = np.array([k for k, s in enumerate(src) if s not in TEST_SOURCES], dtype=int)
    return train, test


def rotation_folds(
    items: list[LabeledVideo], subset: Idx | None = None
) -> list[tuple[Idx, Idx]]:
    """Leave-one-real-source-out. Each fold holds out one real source plus a
    balanced share of the AI accounts; no source is ever on both sides.

    `subset` restricts the rotation to some videos (e.g. the training side only).
    """
    pool = np.arange(len(items)) if subset is None else subset
    src = sources_of(items)
    labels = labels_of(items)
    real = sorted({src[k] for k in pool if labels[k] == 0})
    ai_size = {s: 0 for s in {src[k] for k in pool if labels[k] == 1}}
    for k in pool:
        if labels[k] == 1:
            ai_size[src[k]] += 1
    folds_ai: list[list[str]] = [[] for _ in real]
    load = [0] * len(real)
    for s in sorted(ai_size, key=lambda a: (-ai_size[a], a)):
        j = load.index(min(load))
        folds_ai[j].append(s)
        load[j] += ai_size[s]
    out: list[tuple[Idx, Idx]] = []
    for j, r in enumerate(real):
        held = {r, *folds_ai[j]}
        te = np.array([k for k in pool if src[k] in held], dtype=int)
        tr = np.array([k for k in pool if src[k] not in held], dtype=int)
        assert not ({src[k] for k in tr} & {src[k] for k in te})
        out.append((tr, te))
    return out


@dataclass(frozen=True)
class Report:
    heldout_auc: float
    heldout_acc: float
    rotation_mean: float
    rotation_std: float
    fold_aucs: list[float]

    def row(self) -> str:
        return f"{self.heldout_auc:.3f} | {self.rotation_mean:.3f} ± {self.rotation_std:.3f}"


def summarize(
    y: Idx,
    heldout_scores: NDArray[np.float64],
    heldout_idx: Idx,
    oof: NDArray[np.float64],
    folds: list[tuple[Idx, Idx]],
) -> Report:
    """AUC on the held-out 80, plus mean ± std of per-fold AUC over the rotation."""
    aucs = [safe_auc(y[te], oof[te]) for _, te in folds]
    m, s = mean_std(aucs)
    yt = y[heldout_idx]
    return Report(
        heldout_auc=safe_auc(yt, heldout_scores),
        heldout_acc=float(np.mean((heldout_scores >= 0.5) == yt)),
        rotation_mean=m,
        rotation_std=s,
        fold_aucs=aucs,
    )


def save_scores(
    path: Path, keys: list[str], heldout: NDArray[np.float64], oof: NDArray[np.float64]
) -> None:
    """Scores only (no frames, no file contents), for fusion and the report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, keys=np.array(keys), heldout=heldout, oof=oof)
