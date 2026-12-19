"""Benchmark additional frozen torchvision backbones against shipped v0003.

Downloads weights once (into models/pretrained/) if missing, records SHA-256 in
SHA256SUMS, verifies SHA-256 on load (weights_only=True), extracts embeddings on
the 312 training videos ONLY (never testdata/), and evaluates each solo + fused
with v0003 on the exact same 4-fold rotation and fixed 80 held-out videos.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn
from torchvision.models import (  # type: ignore[import-untyped]
    ConvNeXt_Tiny_Weights,
    Swin_T_Weights,
    ViT_B_16_Weights,
    convnext_tiny,
    swin_t,
    vit_b_16,
)

from truthlens.cnn.detector import concat_multiscale
from truthlens.cnn.frames import load_or_extract
from truthlens.cnn.training import device
from truthlens.cnn.v3 import (
    compute_metrics,
    fit_linear_branch,
    logit,
    pool_embeddings,
    sigmoid,
)
from truthlens.config import load_config
from truthlens.evaluation.data import load_items
from truthlens.evaluation.splits import (
    heldout_split,
    labels_of,
    rotation_folds,
    save_scores,
    sources_of,
    summarize,
)
from truthlens.modeling.dataset import item_key

HERE = Path(__file__).resolve().parents[1]
PRETRAINED = HERE / "models" / "pretrained"
SUMS = PRETRAINED / "SHA256SUMS"
FCACHE = HERE / "features_cache" / "cnn_frames"
ECACHE = HERE / "features_cache"
N, SIZE, IMG_SIZE = 16, 160, 224
CLIP_LO, CLIP_HI = 0.02, 0.98
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _record_and_verify(path: Path) -> None:
    PRETRAINED.mkdir(parents=True, exist_ok=True)
    digest = _sha256(path)
    existing: dict[str, str] = {}
    if SUMS.exists():
        for ln in SUMS.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                existing[parts[-1]] = parts[0]
    if path.name in existing:
        if existing[path.name] != digest:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}")
    else:
        existing[path.name] = digest
        SUMS.write_text(
            "\n".join(f"{h}  {f}" for f, h in sorted(existing.items())) + "\n",
            encoding="utf-8",
        )


def _build_encoder(name: str, dev: torch.device) -> nn.Module:
    if name == "convnext_tiny":
        w = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        fname = "convnext_tiny_im1k_v1.pth"
        net = convnext_tiny(weights=None)
        if not (PRETRAINED / fname).exists():
            torch.save(convnext_tiny(weights=w).state_dict(), PRETRAINED / fname)
        _record_and_verify(PRETRAINED / fname)
        net.load_state_dict(
            torch.load(PRETRAINED / fname, map_location="cpu", weights_only=True)
        )
        enc: nn.Module = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
    elif name == "swin_t":
        w = Swin_T_Weights.IMAGENET1K_V1
        fname = "swin_t_im1k_v1.pth"
        net = swin_t(weights=None)
        if not (PRETRAINED / fname).exists():
            torch.save(swin_t(weights=w).state_dict(), PRETRAINED / fname)
        _record_and_verify(PRETRAINED / fname)
        net.load_state_dict(
            torch.load(PRETRAINED / fname, map_location="cpu", weights_only=True)
        )
        net.head = nn.Identity()
        enc = net
    elif name == "vit_b_16":
        w = ViT_B_16_Weights.IMAGENET1K_V1
        fname = "vit_b_16_im1k_v1.pth"
        net = vit_b_16(weights=None)
        if not (PRETRAINED / fname).exists():
            torch.save(vit_b_16(weights=w).state_dict(), PRETRAINED / fname)
        _record_and_verify(PRETRAINED / fname)
        net.load_state_dict(
            torch.load(PRETRAINED / fname, map_location="cpu", weights_only=True)
        )
        net.heads = nn.Identity()
        enc = net
    else:
        raise ValueError(name)
    enc.eval().to(dev)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.no_grad()
def _extract(name: str, items: list, dev: torch.device) -> NDArray[np.float32]:
    dest = ECACHE / f"cnn_emb_{name}_224.npy"
    if dest.exists():
        arr = np.load(dest, allow_pickle=False)
        if arr.shape[0] == len(items):
            print(f"[{name}] loaded cached {arr.shape}", flush=True)
            return np.asarray(arr, dtype=np.float32)

    t0 = time.time()
    print(f"[{name}] loading encoder (will download once if missing)...", flush=True)
    enc = _build_encoder(name, dev)
    mean = torch.tensor(_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=dev).view(1, 3, 1, 1)
    rows: list[NDArray[np.float32]] = []
    for k, it in enumerate(items):
        fr = load_or_extract(FCACHE, it.path, N, SIZE)
        x = torch.from_numpy(fr.copy()).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(
            x,
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        e = enc((x - mean) / std).detach().cpu().numpy().astype(np.float32)
        rows.append(e)
        if k % 60 == 0:
            print(f"  [{name}] {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    out = np.stack(rows).astype(np.float32)
    np.save(dest, out, allow_pickle=False)
    print(f"[{name}] saved {out.shape} in {time.time() - t0:.1f}s", flush=True)
    return out


def _score(
    label: str,
    x: NDArray[np.float64],
    y: NDArray[np.int_],
    src: list[str],
    train: NDArray[np.int_],
    test: NDArray[np.int_],
    folds: list[tuple[NDArray[np.int_], NDArray[np.int_]]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for k, (tr, te) in enumerate(folds):
        br = fit_linear_branch(
            x[tr],
            y[tr],
            [src[int(i)] for i in tr],
            source_balanced=True,
            calibrate=True,
            seed=k,
        )
        oof[te] = np.clip(br.predict(x[te], calibrate=True), CLIP_LO, CLIP_HI)
    br_h = fit_linear_branch(
        x[train],
        y[train],
        [src[int(i)] for i in train],
        source_balanced=True,
        calibrate=True,
        seed=0,
    )
    held = np.clip(br_h.predict(x[test], calibrate=True), CLIP_LO, CLIP_HI)
    rep = summarize(y, held, test, oof, folds)
    om = compute_metrics(y, oof)
    hm = compute_metrics(y[test], held)
    print(
        f"{label:28s} | rotAUC={rep.rotation_mean:.3f}±{rep.rotation_std:.3f} "
        f"oofAcc={om.acc:.3f} oofBrier={om.brier:.3f} "
        f"| testAUC={hm.auc:.3f} testAcc={hm.acc:.3f} testBrier={hm.brier:.3f} "
        f"meanR/A={hm.real_mean:.3f}/{hm.ai_mean:.3f}",
        flush=True,
    )
    return oof, held


def main() -> int:
    items = load_items(HERE.parent / "data", load_config())
    y, src = labels_of(items), sources_of(items)
    keys = [item_key(i) for i in items]
    train, test = heldout_split(items)
    folds = rotation_folds(items)
    dev = device()
    print(
        f"device={dev}, videos={len(items)}, train={len(train)}, test={len(test)}",
        flush=True,
    )

    # Current shipped v0003 reference
    e_v3 = np.load(ECACHE / "cnn_emb_effb0.npy", allow_pickle=False)
    e_v4 = np.load(ECACHE / "cnn_emb_effb0_2crop224.npy", allow_pickle=False)
    x_v0003 = concat_multiscale(e_v3, e_v4, l2_norm=True)
    o_ref, h_ref = _score(
        "v0003 (EffNet 160+2crop224)", x_v0003, y, src, train, test, folds
    )

    embs: dict[str, NDArray[np.float32]] = {}
    oofs: dict[str, NDArray[np.float64]] = {"v0003": o_ref}
    helds: dict[str, NDArray[np.float64]] = {"v0003": h_ref}

    for name in ("convnext_tiny", "swin_t", "vit_b_16"):
        e = _extract(name, items, dev)
        embs[name] = e
        x = pool_embeddings(e, l2_norm=True)
        o, h = _score(f"{name}_solo", x, y, src, train, test, folds)
        oofs[name] = o
        helds[name] = h
        save_scores(HERE / "work" / "scores" / f"backbone_{name}.npz", keys, h, o)

    # Concat multi-backbone representations (same zero-tuning v3 recipe!)
    x_ec = np.concatenate(
        [x_v0003, pool_embeddings(embs["convnext_tiny"], l2_norm=True)], axis=1
    )
    _score("concat(v0003+convnext)", x_ec, y, src, train, test, folds)
    x_es = np.concatenate(
        [x_v0003, pool_embeddings(embs["swin_t"], l2_norm=True)], axis=1
    )
    _score("concat(v0003+swin_t)", x_es, y, src, train, test, folds)
    x_ev = np.concatenate(
        [x_v0003, pool_embeddings(embs["vit_b_16"], l2_norm=True)], axis=1
    )
    _score("concat(v0003+vit_b_16)", x_ev, y, src, train, test, folds)
    x_all = np.concatenate(
        [x_v0003]
        + [
            pool_embeddings(embs[k], l2_norm=True)
            for k in ("convnext_tiny", "swin_t", "vit_b_16")
        ],
        axis=1,
    )
    o_all, h_all = _score("concat(all_4_backbones)", x_all, y, src, train, test, folds)
    save_scores(
        HERE / "work" / "scores" / "backbone_all4_concat.npz", keys, h_all, o_all
    )

    # Equal-weight logit average (zero extra parameters!)
    for label, names in [
        ("logit_avg(v0003+convnext)", ["v0003", "convnext_tiny"]),
        ("logit_avg(v0003+swin_t)", ["v0003", "swin_t"]),
        ("logit_avg(v0003+vit_b_16)", ["v0003", "vit_b_16"]),
        ("logit_avg(all_4)", ["v0003", "convnext_tiny", "swin_t", "vit_b_16"]),
    ]:
        ob = np.clip(
            sigmoid(np.mean([logit(oofs[n]) for n in names], axis=0)), CLIP_LO, CLIP_HI
        )
        hb = np.clip(
            sigmoid(np.mean([logit(helds[n]) for n in names], axis=0)), CLIP_LO, CLIP_HI
        )
        rep = summarize(y, hb, test, ob, folds)
        om = compute_metrics(y, ob)
        hm = compute_metrics(y[test], hb)
        print(
            f"{label:28s} | rotAUC={rep.rotation_mean:.3f}±{rep.rotation_std:.3f} "
            f"oofAcc={om.acc:.3f} oofBrier={om.brier:.3f} "
            f"| testAUC={hm.auc:.3f} testAcc={hm.acc:.3f} testBrier={hm.brier:.3f} "
            f"meanR/A={hm.real_mean:.3f}/{hm.ai_mean:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
