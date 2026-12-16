"""Known-answer tests for the extractors and preprocessing, on synthetic video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.synth import make_video
from truthlens.config import AppConfig
from truthlens.features import registry
from truthlens.features.pipeline import FeaturePipeline
from truthlens.ingest.sampler import plan_indices


@pytest.fixture()
def pipe(cfg: AppConfig) -> FeaturePipeline:
    return FeaturePipeline(cfg, registry.build(cfg.features.enabled), None)


def feats(pipe: FeaturePipeline, path: Path) -> dict[str, float]:
    return pipe.run(path).values


def test_static_video_has_near_zero_temporal_change(
    pipe: FeaturePipeline, tmp_path: Path
) -> None:
    f = feats(
        pipe,
        make_video(tmp_path / "s.mp4", "fake", 1, static=True, blur=0.0, noise=0.0),
    )
    assert f["temporal.flow_mag_mean"] < 0.05
    moving = feats(pipe, make_video(tmp_path / "m.mp4", "fake", 1, noise=0.0))
    assert f["temporal.diff_mean"] < moving["temporal.diff_mean"]


def test_noise_feature_rises_monotonically(
    pipe: FeaturePipeline, tmp_path: Path
) -> None:
    vals = [
        feats(pipe, make_video(tmp_path / f"n{s}.mp4", "fake", 5, noise=s, blur=0.0))[
            "noise.resid_std"
        ]
        for s in (0.0, 4.0, 8.0, 14.0)
    ]
    assert vals == sorted(vals) and vals[-1] > vals[0] * 2


def test_sharpness_falls_with_blur(pipe: FeaturePipeline, tmp_path: Path) -> None:
    vals = [
        feats(pipe, make_video(tmp_path / f"b{b}.mp4", "fake", 5, noise=0.0, blur=b))[
            "noise.lap_logvar"
        ]
        for b in (0.01, 1.0, 2.0, 3.5)
    ]
    assert vals == sorted(vals, reverse=True)


def _redraw(src: Path, dst: Path, fn: object) -> Path:
    cap = cv2.VideoCapture(str(src))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fn(fr))  # type: ignore[operator]
    cap.release()
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for fr in frames:
        out.write(fr)
    out.release()
    return dst


def test_black_bars_are_cropped(pipe: FeaturePipeline, tmp_path: Path) -> None:
    base = make_video(tmp_path / "base.mp4", "real", 9)
    barred = _redraw(
        base,
        tmp_path / "bars.mp4",
        lambda f: cv2.copyMakeBorder(
            f, 40, 40, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        ),
    )
    a, b = feats(pipe, base), feats(pipe, barred)
    for k in ("noise.lap_logvar", "color.sat_mean", "noise.resid_std"):
        assert abs(a[k] - b[k]) <= 0.2 * max(abs(a[k]), 1e-6), k


def test_corner_logo_is_excluded(pipe: FeaturePipeline, tmp_path: Path) -> None:
    base = make_video(tmp_path / "base.mp4", "real", 11)

    def logo(f: np.ndarray) -> np.ndarray:
        f = f.copy()
        h, w = f.shape[:2]
        f[: int(h * 0.1), : int(w * 0.2)] = (255, 255, 255)
        return f

    with_logo = _redraw(base, tmp_path / "logo.mp4", logo)
    a, b = feats(pipe, base), feats(pipe, with_logo)
    for k in ("color.clipped_share", "color.val_std"):
        assert abs(a[k] - b[k]) <= 0.25 * max(abs(a[k]), 0.02), k


def test_sampler_is_deterministic_and_windows_are_consecutive(cfg: AppConfig) -> None:
    s1, w1 = plan_indices(300, cfg.ingest)
    s2, w2 = plan_indices(300, cfg.ingest)
    assert (s1, w1) == (s2, w2)
    assert len(s1) == cfg.ingest.spatial_frames
    for w in w1:
        assert w == list(range(w[0], w[0] + cfg.ingest.window_len))


def test_all_features_finite(pipe: FeaturePipeline, one_video: Path) -> None:
    f = feats(pipe, one_video)
    assert len(f) >= 30 and all(np.isfinite(v) for v in f.values())


def test_cache_hit_matches_fresh_run(
    cfg: AppConfig, one_video: Path, tmp_path: Path
) -> None:
    p = FeaturePipeline(cfg, registry.build(cfg.features.enabled), tmp_path / "c")
    a = p.run(one_video).values
    b = p.run(one_video).values  # served from the cache
    assert a == b and any((tmp_path / "c").rglob("*.json"))


def test_metadata_extractor_is_off_by_default(cfg: AppConfig) -> None:
    assert "metadata" not in [
        e.name for e in registry.build(cfg.features.enabled, cfg.features.use_metadata)
    ]
