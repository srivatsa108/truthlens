from pathlib import Path

import numpy as np

from truthlens.domain.interfaces import LabeledVideo
from truthlens.evaluation.splits import (
    TEST_SOURCES,
    heldout_split,
    labels_of,
    rotation_folds,
    sources_of,
    summarize,
)


def _items() -> list[LabeledVideo]:
    out = []
    for r in ("a", "b", "c", "standup_harshgujral"):
        out += [
            LabeledVideo(Path(f"{r}_c{i:03d}.mp4"), f"{r}_c{i:03d}.mp4", 0)
            for i in range(6)
        ]
    for acc, n in (
        ("alvaya", 5),
        ("thomas", 3),
        ("x", 6),
        ("y", 5),
        ("z", 4),
        ("w", 3),
    ):
        out += [
            LabeledVideo(Path(f"{acc}_{i}.mp4"), f"{acc}_{i}.mp4", 1) for i in range(n)
        ]
    return out


def test_heldout_is_exactly_the_test_sources() -> None:
    items = _items()
    tr, te = heldout_split(items)
    src = sources_of(items)
    assert {src[k] for k in te} == set(TEST_SOURCES)
    assert not ({src[k] for k in tr} & TEST_SOURCES)
    assert len(tr) + len(te) == len(items)


def test_rotation_never_shares_a_source_and_covers_everyone() -> None:
    items = _items()
    folds = rotation_folds(items)
    src = sources_of(items)
    assert len(folds) == 4
    for tr, te in folds:
        assert not ({src[k] for k in tr} & {src[k] for k in te})
    held = np.concatenate([te for _, te in folds])
    assert sorted(held.tolist()) == list(range(len(items)))


def test_rotation_on_the_training_side_never_touches_test_sources() -> None:
    items = _items()
    train, _ = heldout_split(items)
    src = sources_of(items)
    for tr, te in rotation_folds(items, train):
        assert not ({src[k] for k in [*tr, *te]} & TEST_SOURCES)


def test_summarize_perfect_scores() -> None:
    items = _items()
    y = labels_of(items)
    _, te = heldout_split(items)
    folds = rotation_folds(items)
    rep = summarize(y, y[te].astype(float), te, y.astype(float), folds)
    assert (
        rep.heldout_auc == 1.0 and rep.rotation_mean == 1.0 and rep.rotation_std == 0.0
    )
