"""Logic-correctness tests: controls, splits, calibration, verdicts, SHAP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from truthlens.config import AppConfig
from truthlens.domain.models import Verdict
from truthlens.errors import IntegrityError
from truthlens.explain.justification import (
    EvidenceItem,
    JustificationReport,
    ModelLevel,
    Reliability,
    render_html,
)
from truthlens.explain.shap_explainer import ShapExplainer
from truthlens.modeling import trainer as T
from truthlens.modeling.calibration import Calibrator, choose_thresholds
from truthlens.modeling.cv import (
    bootstrap_ci,
    check_split_integrity,
    cross_val_oof,
    grouped_splits,
    mean_std,
    safe_auc,
)
from truthlens.modeling.grouping import filename_stem, infer_groups
from truthlens.modeling.store import ModelRegistry
from truthlens.services.detection_service import verdict_for


def toy(
    n: int = 120, signal: float = 2.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    g = np.repeat(np.arange(n // 4), 4)
    rng.shuffle(g)
    x = rng.normal(size=(n, 6))
    x[:, 0] += signal * y
    return x, y, g


def test_no_group_on_both_sides_of_any_split() -> None:
    x, y, g = toy()
    splits = grouped_splits(y, g, 5, 3, 1)
    check_split_integrity(splits, g)
    # and the check itself fires when a group straddles a split
    bad = [[(np.array([0, 1, 2]), np.array([3, 4]))]]
    with pytest.raises(AssertionError):
        check_split_integrity(bad, np.array([0, 1, 2, 0, 1]))


def test_planted_signal_gives_high_auc_and_shuffled_labels_give_chance(
    cfg: AppConfig,
) -> None:
    x, y, g = toy(n=160, signal=3.5)
    reps = grouped_splits(y, g, 5, 2, 3)
    _, real = cross_val_oof(
        T.factory_for("rf", T.default_params("rf"), cfg, 0), x, y, reps
    )
    assert mean_std(real)[0] > 0.9
    shuf = np.random.default_rng(1).permutation(y)
    _, null = cross_val_oof(
        T.factory_for("rf", T.default_params("rf"), cfg, 0), x, shuf, reps
    )
    assert 0.35 < mean_std(null)[0] < 0.65  # leakage would push this far above 0.5


@pytest.mark.parametrize("name", ["logistic", "tree", "rf", "gb", "mlp", "ensemble"])
def test_every_candidate_trains_and_scores(name: str, cfg: AppConfig) -> None:
    x, y, g = toy(n=100)
    reps = grouped_splits(y, g, 4, 1, 0)
    _, folds = cross_val_oof(
        T.factory_for(name, T.default_params(name), cfg, 0), x, y, reps
    )
    assert mean_std(folds)[0] > 0.8


def test_search_budget_is_respected(cfg: AppConfig) -> None:
    x, y, g = toy(n=80)
    calls: list[int] = []
    orig = T.inner_score
    T.inner_score = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]  # type: ignore[assignment]
    try:
        T.random_search("rf", x, y, g, cfg, 0)
    finally:
        T.inner_score = orig  # type: ignore[assignment]
    assert len(calls) == cfg.model.search_budget <= 20


def test_tie_break_prefers_explainable_model_within_one_std() -> None:
    res = {"gb": {"auc_mean": 0.80, "auc_std": 0.05}, "rf": {"auc_mean": 0.77, "auc_std": 0.05},
           "tree": {"auc_mean": 0.60, "auc_std": 0.05}}  # fmt: skip
    assert T.pick_winner(res)[0] == "rf"
    res["rf"]["auc_mean"] = 0.70  # now more than one std behind
    assert T.pick_winner(res)[0] == "gb"


@pytest.mark.parametrize("kind", ["platt", "isotonic"])
def test_calibration_is_monotonic_and_bounded(kind: str) -> None:
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 300)
    y = (rng.uniform(0, 1, 300) < raw**2).astype(int)
    cal = Calibrator.fit(raw, y, kind)
    out = cal.transform(np.linspace(0, 1, 101))
    assert (np.diff(out) >= -1e-9).all() and out.min() >= 0 and out.max() <= 1
    again = Calibrator.from_dict(cal.to_dict()).transform(np.linspace(0, 1, 101))
    assert np.allclose(out, again)


def test_verdict_boundaries_are_exact() -> None:
    lo, hi = 0.35, 0.65
    assert verdict_for(0.3499, lo, hi) is Verdict.LIKELY_REAL
    assert verdict_for(0.35, lo, hi) is Verdict.UNCERTAIN
    assert verdict_for(0.65, lo, hi) is Verdict.UNCERTAIN
    assert verdict_for(0.6501, lo, hi) is Verdict.LIKELY_AI


def test_thresholds_fall_back_when_model_is_weak() -> None:
    rng = np.random.default_rng(0)
    p, y = rng.uniform(0, 1, 200), rng.integers(0, 2, 200)
    low, high, unc = choose_thresholds(p, y, (0.35, 0.65))
    assert (low, high) == (0.35, 0.65) and 0 <= unc <= 1


def test_bootstrap_ci_contains_point_and_is_ordered() -> None:
    x, y, g = toy(n=120, signal=1.0)
    p = x[:, 0]
    point, lo, hi = bootstrap_ci(y, p, safe_auc, 200, 0, g)
    assert lo <= point <= hi and 0.5 < point < 1.0


def test_grouping_merges_duplicates_and_stems() -> None:
    meta = pd.DataFrame({"name": [f"clip_{i}.mp4" for i in range(12)], "duration_s": [10.0] * 12,
                         "fps": [30.0] * 12, "width": [720] * 12, "height": [1280] * 12,
                         "codec": ["h264"] * 12, "color_mean_b": np.linspace(0, 255, 12)})  # fmt: skip
    g = infer_groups(meta, "metadata_cluster", 4, 0, [(0, 11)])
    assert g[0] == g[11]
    assert filename_stem("Reel_Cyber 12 (3).mp4") == filename_stem("reelcyber7.mov")


def fitted(name: str, cfg: AppConfig):  # type: ignore[no-untyped-def]
    x, y, _ = toy(n=100)
    model = T.final_fit(name, T.default_params(name), x, y, cfg)
    return model, x


@pytest.mark.parametrize("name", ["rf", "tree", "gb", "logistic", "mlp", "ensemble"])
def test_shap_contributions_sum_to_model_output(name: str, cfg: AppConfig) -> None:
    model, x = fitted(name, cfg)
    ex = ShapExplainer(model, x)
    assert ex.additivity_gap(x[:25]) < 1e-4


def make_registry(tmp_path: Path, cfg: AppConfig) -> tuple[ModelRegistry, str]:
    model, x = fitted("rf", cfg)
    cal = Calibrator.fit(model.predict_proba(x)[:, 1], toy(n=100)[1], "platt")
    manifest = {"model_name": "rf", "features": [f"f{i}" for i in range(6)], "calibrator": cal.to_dict(),
                "thresholds": {"low": 0.35, "high": 0.65}, "metrics": {}, "config_sha256": "x"}  # fmt: skip
    iso = IsolationForest(random_state=0).fit(x)
    extras = {
        "train_x": x,
        "train_y": toy(n=100)[1],
        "novelty": iso,
        "novelty_cut": -0.1,
    }
    reg = ModelRegistry(tmp_path / "models")
    return reg, reg.save(model, extras, manifest)


def test_model_hash_is_verified_and_a_changed_byte_fails(
    tmp_path: Path, cfg: AppConfig
) -> None:
    reg, v = make_registry(tmp_path, cfg)
    assert reg.load(v).model_name == "rf"
    path = tmp_path / "models" / v / "model.skops"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(IntegrityError):
        reg.load(v)


def test_registry_never_overwrites_and_rolls_back(
    tmp_path: Path, cfg: AppConfig
) -> None:
    reg, v1 = make_registry(tmp_path, cfg)
    model, x = fitted("rf", cfg)
    v2 = reg.save(model, {"train_x": x, "train_y": toy(n=100)[1], "novelty": IsolationForest().fit(x), "novelty_cut": 0.0},
                  {**reg.manifest(v1)})  # fmt: skip
    assert v1 != v2 and reg.versions() == [v1, v2]
    reg.set_current(v2, "test")
    assert reg.current() == v2
    assert reg.rollback() == v1 and reg.current() == v1
    actions = [e["action"] for e in reg.audit_log()]
    assert actions.count("saved") == 2 and "rollback" in actions


def test_report_template_escapes_hostile_text() -> None:
    evil = "<script>alert(1)</script>"
    item = EvidenceItem(
        feature="x",
        label=evil,
        sentence=evil,
        value=1,
        shap=0.1,
        percentile_real=50,
        percentile_fake=50,
        towards="AI",
    )
    rep = JustificationReport(
        p_fake=0.9, verdict=evil, band_low=0.8, band_high=0.95, band_note=evil,
        evidence_for=[item], counter_evidence=[item], counterfactual=evil,
        reliability=Reliability(novelty_score=0, outside_training=False, novelty_note=evil, quality_warnings=[evil], calibration_statement=evil),
        model_level=ModelLevel(model_name=evil, version="v1", cv_auc=0.8, cv_auc_ci=[0.7, 0.9], reason=evil, limitations=[evil]),
        frames=[],
    )  # fmt: skip
    out = render_html(rep)
    assert "<script>" not in out and "&lt;script&gt;" in out
