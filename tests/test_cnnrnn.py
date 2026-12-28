from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from scripts.fetch_data import gather
from scripts.fetch_data import main as fetch_main

from tests.synth import make_video
from truthlens.cnnrnn.data import Item, collect, holdout, prepare
from truthlens.cnnrnn.evaluate import by_source, fit_platt, report
from truthlens.cnnrnn.model import TraceNet, residual
from truthlens.cnnrnn.train import TrainConfig, predict_logits, source_weights, train


def _items(spec: dict[tuple[int, str], int]) -> list[Item]:
    return [
        Item(Path(f"{s}_{i}.mp4"), label, s)
        for (label, s), n in spec.items()
        for i in range(n)
    ]


def _tiny() -> TraceNet:
    return TraceNet(width=4, trace_width=4, hidden=8)


def test_frame_order_changes_the_score() -> None:
    torch.manual_seed(0)
    model = _tiny().eval()
    x = torch.rand(1, 4, 3, 32, 32)
    assert model(x).shape == (1,)
    assert not torch.allclose(model(x), model(x.flip(1)), atol=1e-9, rtol=0)


def test_residual_is_blind_to_flat_colour_and_sees_noise() -> None:
    assert residual(torch.full((1, 3, 8, 8), 0.7)).abs().max() < 1e-5
    assert residual(torch.rand(1, 3, 8, 8)).abs().max() > 0.1


def test_attention_weights_cover_the_frames() -> None:
    model = _tiny().eval()
    weights = model.attention(torch.rand(2, 5, 3, 32, 32))
    assert weights.shape == (2, 5)
    assert torch.allclose(weights.sum(1), torch.ones(2))


def test_holdout_takes_videos_from_every_source() -> None:
    items = _items({(0, "a"): 10, (1, "x"): 10, (1, "y"): 5})
    tr, va = holdout(items, val_share=0.2)
    assert not set(tr) & set(va) and len(tr) + len(va) == 25
    assert sorted(items[i].source for i in va) == ["a", "a", "x", "x", "y"]


def test_holdout_needs_both_classes() -> None:
    with pytest.raises(ValueError, match="both"):
        holdout(_items({(0, "a"): 4}))


def test_by_source_reports_each_source() -> None:
    items = _items({(0, "a"): 2, (1, "x"): 2})
    got = by_source(items, np.array([0.1, 0.9, 0.8, 0.7]))
    assert got == {"a": {"n": 2, "correct": 0.5}, "x": {"n": 2, "correct": 1.0}}


def test_source_weights_balance_classes_and_sources() -> None:
    w = source_weights(_items({(0, "a"): 9, (0, "b"): 1, (1, "x"): 2}))
    assert w[:10].sum() == pytest.approx(0.5)
    assert w[:9].sum() == pytest.approx(w[9])


def test_report_known_values() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.9, 0.2, 0.7, 0.8])
    r = report(y, p, 0.35, 0.65)
    assert r["confusion"] == [[2, 1], [1, 2]]
    assert r["verdicts"] == [[1, 1, 1], [1, 0, 2]]
    assert r["precision"] == r["recall"] == r["f1"] == pytest.approx(2 / 3)


def test_platt_never_reverses_the_ranking() -> None:
    logits = np.array([2.0, 1.0, -1.0, -2.0])
    platt = fit_platt(logits, np.array([0, 0, 1, 1]))
    assert (platt.a, platt.b) == (1.0, 0.0)


def test_train_end_to_end_and_resume(tmp_path: Path) -> None:
    for label, folder in ((0, "real"), (1, "ai")):
        for source in ("one", "two"):
            d = tmp_path / "data" / folder / source
            d.mkdir(parents=True)
            for i in range(3):
                kind = "real" if label == 0 else "fake"
                make_video(d / f"{i}.mp4", kind, seed=10 * label + i)
    (tmp_path / "data" / "ai" / "one" / "broken.mp4").write_bytes(b"not a video")
    items, files, failed = prepare(collect(tmp_path / "data"), tmp_path / "frames")
    assert len(items) == 12 and len(failed) == 1
    tr, va = holdout(items, val_share=0.34)
    sets = [([items[i] for i in ix], [files[i] for i in ix]) for ix in (tr, va)]
    cfg = TrainConfig(epochs=(1, 1, 1), batch_videos=2, frame_batch=4)
    ckpt = tmp_path / "ckpt.pt"
    model = train(_tiny(), *sets, ckpt, cfg, log=lambda _: None)
    assert np.isfinite(predict_logits(model, sets[1][1])).all()
    lines: list[str] = []
    train(_tiny(), *sets, ckpt, cfg, log=lines.append)
    assert lines == []  # everything was already done


def test_gather_ignores_non_videos_and_escaping_paths(tmp_path: Path) -> None:
    src = tmp_path / "dl"
    src.mkdir()
    with zipfile.ZipFile(src / "a.zip", "w") as z:
        z.writestr("../../escape.mp4", b"x")
        z.writestr("readme.txt", b"x")
    assert gather(src, tmp_path / "out", limit=10) == 1
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["000000.mp4"]
    assert not (tmp_path / "escape.mp4").exists()


def test_fetch_refuses_an_empty_licence() -> None:
    with pytest.raises(SystemExit):
        fetch_main(["hf", "a/b", "--label", "ai", "--licence", " "])


def test_report_has_error_rate_ranking_and_probability_metrics() -> None:
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9])
    r = report(y, p, 0.35, 0.65)
    assert r["specificity"] == r["false_positive_rate"] == 0.5
    assert r["false_negative_rate"] == r["balanced_accuracy"] == 0.5
    assert r["mcc"] == pytest.approx(0.0)
    assert r["pr_auc"] == pytest.approx(5 / 6)
    assert r["eer"] == pytest.approx(0.5)
    assert r["brier"] == pytest.approx(0.185)
    assert r["log_loss"] == pytest.approx(-np.log([0.9, 0.4, 0.4, 0.9]).mean())
    assert (r["decided_share"], r["decided_accuracy"]) == (0.5, 1.0)


def test_report_leaves_two_class_metrics_empty_for_one_class() -> None:
    r = report(np.array([1, 1]), np.array([0.5, 0.5]), 0.35, 0.65)
    for key in ("pr_auc", "eer", "balanced_accuracy", "mcc", "specificity"):
        assert r[key] is None, key
    assert r["decided_share"] == 0.0 and r["decided_accuracy"] is None
