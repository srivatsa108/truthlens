"""Frames -> calibrated p_fake, an uncertainty band, a per-frame timeline, novelty.

Offline; the only file read besides the model is the SHA-256-checked backbone.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from truthlens.cnn.artifact import LoadedCnn
from truthlens.cnn.crops import Crops
from truthlens.cnn.frames import FrameStack
from truthlens.cnn.gradcam import make_gradcam_overlays
from truthlens.cnn.pretrained import FrameEmbedder, VitB16Embedder
from truthlens.cnn.training import device
from truthlens.cnn.v3 import pool_embeddings


def concat_multiscale(
    emb_global: NDArray[np.float32],
    emb_crops: NDArray[np.float32],
    *,
    l2_norm: bool = True,
    include_temporal: bool = False,
) -> NDArray[np.float64]:
    """Concatenate pooled global (160 px) and 2-crop (224 px) embedding views."""
    xg = pool_embeddings(emb_global, l2_norm=l2_norm, include_temporal=include_temporal)
    xc = pool_embeddings(emb_crops, l2_norm=l2_norm, include_temporal=include_temporal)
    return np.concatenate([xg, xc], axis=1)


@dataclass(frozen=True)
class CnnScore:
    p_fake: float
    band: tuple[float, float]
    frame_probs: NDArray[np.float64]  # one calibrated score per sampled frame
    novelty: float  # mean cosine similarity to the 5 closest training videos
    outside_training: bool
    blocks: dict[str, float] | None = None  # signed push toward AI per input block
    feature_dim: int = 0
    features_ok: bool = True  # features finite and the size the model expects


def _unit(a: NDArray[np.float64]) -> NDArray[np.float64]:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def cross_source_novelty_cut(
    train_pooled: NDArray[np.float64],
    sources: list[str],
    percentile: float = 5.0,
) -> float:
    """Leave-one-source-out 5th percentile top-5 cosine similarity.

    Avoids comparing clips to same-recording siblings, which inflates the cut
    and falsely flags legitimate unseen sources as out-of-distribution.
    """
    u = _unit(train_pooled)
    src_arr = np.array(sources)
    sim = u @ u.T
    scores: list[float] = []
    for i in range(len(u)):
        cross = np.where(src_arr != src_arr[i])[0]
        if cross.size == 0:
            continue
        k = min(5, cross.size)
        scores.append(float(np.sort(sim[i, cross])[-k:].mean()))
    if not scores:
        return 0.0
    return float(np.percentile(scores, percentile))


class CnnScorer:
    def __init__(self, loaded: LoadedCnn, weights_dir: Path) -> None:
        self._m = loaded
        rec = loaded.manifest["recipe"]
        self._l2, self._temporal = bool(rec["l2_norm"]), bool(rec["include_temporal"])
        self._with_vit = bool(rec.get("with_vit_b_16", False))
        c = loaded.manifest["clip"]
        self._clip = (float(c[0]), float(c[1]))
        dev = device()
        self._embedder = FrameEmbedder(weights_dir, dev)
        self._vit: VitB16Embedder | None = (
            VitB16Embedder(weights_dir, dev) if self._with_vit else None
        )
        self._lock = threading.Lock()  # one embedder, shared across batch threads
        self._train_u = _unit(loaded.train_pooled)
        stored_cut = loaded.manifest.get("novelty_cut")
        self._nov_cut = (
            float(stored_cut) if stored_cut is not None else self._novelty_cut()
        )

    @property
    def version(self) -> str:
        return self._m.version

    def _nov(
        self, u: NDArray[np.float64], skip_self: bool = False
    ) -> NDArray[np.float64]:
        sim = np.sort(u @ self._train_u.T, axis=1)[:, ::-1]
        top = sim[:, 1:6] if skip_self else sim[:, :5]
        return np.asarray(top.mean(axis=1))

    def _novelty_cut(self) -> float:
        """5th percentile of the training videos' own (leave-self-out) novelty."""
        return float(np.percentile(self._nov(self._train_u, skip_self=True), 5))

    def _prob(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        p = self._m.branch.predict(x, calibrate=True)
        return np.asarray(np.clip(p, *self._clip))

    def score(self, frames: FrameStack, seed: int = 0) -> CnnScore:
        with self._lock:
            emb = self._embedder.embed(frames)
        pooled = pool_embeddings(
            emb[None], l2_norm=self._l2, include_temporal=self._temporal
        )
        p = float(self._prob(pooled)[0])
        frame_x = pool_embeddings(
            emb[:, None, :], l2_norm=self._l2, include_temporal=self._temporal
        )
        frame_p = self._prob(frame_x)
        rng = np.random.default_rng(seed)
        boots = np.stack([emb[rng.integers(0, len(emb), len(emb))] for _ in range(200)])
        bp = self._prob(
            pool_embeddings(boots, l2_norm=self._l2, include_temporal=self._temporal)
        )
        lo, hi = (float(v) for v in np.percentile(bp, [5, 95]))
        nov = float(self._nov(_unit(pooled))[0])
        return CnnScore(p, (min(lo, p), max(hi, p)), frame_p, nov, nov < self._nov_cut)

    def _block_push(
        self, pooled: NDArray[np.float64], names: list[str], sizes: list[int]
    ) -> tuple[dict[str, float] | None, bool]:
        """Exact signed contribution of each input block to the calibrated log-odds.

        The model is linear, so log-odds = bias + sum over features of weight x standardised
        value. Positive pushes toward AI. Returns (None, ok) if the model is not that shape.
        """
        try:
            pipe = self._m.branch.pipe
            scaler, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
            dim = int(scaler.n_features_in_)
            ok = bool(np.isfinite(pooled).all()) and pooled.shape[1] == dim
            if not ok or sum(sizes) != dim:
                return None, ok
            z = (pooled[0] - scaler.mean_) / np.maximum(scaler.scale_, 1e-8)
            push = clf.coef_[0] * z
            platt = self._m.branch.platt
            a, b = (platt.a, platt.b) if platt is not None else (1.0, 0.0)
            out: dict[str, float] = {}
            start = 0
            for name, size in zip(names, sizes, strict=True):
                out[name] = float(a * push[start : start + size].sum())
                start += size
            out["Starting point (bias)"] = float(a * float(clf.intercept_[0]) + b)
            return out, True
        except (KeyError, AttributeError, ValueError):
            return None, bool(np.isfinite(pooled).all())

    def score_multiscale(
        self, frames: FrameStack, crops: Crops, seed: int = 0
    ) -> CnnScore:
        """Score using 160 px global + 2-crop 224 px EfficientNet-B0 (+ optional ViT-B/16)."""
        n_fr, n_cr, sz, _, ch = crops.shape
        with self._lock:
            e_glob = self._embedder.embed(frames)
            e_crop = (
                self._embedder.embed(crops.reshape(-1, sz, sz, ch))
                .reshape(n_fr, n_cr, -1)
                .mean(axis=1)
                .astype(np.float32)
            )
            e_vit = self._vit.embed(frames) if self._vit is not None else None

        def _feat(
            eg: NDArray[np.float32],
            ec: NDArray[np.float32],
            ev: NDArray[np.float32] | None,
        ) -> NDArray[np.float64]:
            base = concat_multiscale(
                eg, ec, l2_norm=self._l2, include_temporal=self._temporal
            )
            if ev is None:
                return base
            xv = pool_embeddings(ev, l2_norm=self._l2, include_temporal=self._temporal)
            return np.concatenate([base, xv], axis=1)

        pooled = _feat(
            e_glob[None],
            e_crop[None],
            None if e_vit is None else e_vit[None],
        )
        p = float(self._prob(pooled)[0])
        frame_x = _feat(
            e_glob[:, None, :],
            e_crop[:, None, :],
            None if e_vit is None else e_vit[:, None, :],
        )
        frame_p = self._prob(frame_x)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(e_glob), (200, len(e_glob)))
        bp = self._prob(
            _feat(
                e_glob[idx],
                e_crop[idx],
                None if e_vit is None else e_vit[idx],
            )
        )
        lo, hi = (float(v) for v in np.percentile(bp, [5, 95]))
        nov = float(self._nov(_unit(pooled))[0])
        names = [
            "Whole-frame view (EfficientNet-B0, 160 px)",
            "Detail crops (EfficientNet-B0, 224 px)",
        ]
        sizes = [int(e_glob.shape[1]), int(e_crop.shape[1])]
        if e_vit is not None:
            names.append("Whole-frame view (ViT-B/16)")
            sizes.append(int(e_vit.shape[1]))
        blocks, ok = self._block_push(pooled, names, sizes)
        return CnnScore(
            p,
            (min(lo, p), max(hi, p)),
            frame_p,
            nov,
            nov < self._nov_cut,
            blocks,
            int(pooled.shape[1]),
            ok,
        )

    def gradcam(
        self,
        frames: FrameStack,
        indices: list[int],
        frame_probs: NDArray[np.float64],
    ) -> dict[int, NDArray[np.uint8]]:
        """Exact Grad-CAM overlays for the selected global frames."""
        with self._lock:
            return make_gradcam_overlays(
                self._embedder._body,  # noqa: SLF001 - same package family
                self._m.branch.pipe,
                frames,
                indices,
                frame_probs,
                self._embedder._dev,  # noqa: SLF001 - same package family
                l2_norm=self._l2,
            )
