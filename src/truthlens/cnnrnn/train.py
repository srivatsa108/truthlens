"""Three training stages: CNN on frames, GRU on the CNN, then both together."""

from __future__ import annotations

import io
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from truthlens.cnnrnn.data import FRAMES, STRIDE, Item, load, window
from truthlens.cnnrnn.model import TraceNet
from truthlens.modeling.cv import safe_auc

CROP = 128
STAGES = ("cnn", "gru", "finetune")


@dataclass(frozen=True)
class TrainConfig:
    epochs: tuple[int, int, int] = (20, 10, 10)
    lr: tuple[float, float, float] = (2e-3, 1e-3, 2e-4)
    batch_videos: int = 16
    frame_batch: int = 64
    patience: int = 5
    seed: int = 0


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def source_weights(items: list[Item]) -> NDArray[np.float64]:
    """Each class counts half, and each source equally inside its class."""
    count: dict[str, int] = {}
    for it in items:
        count[it.source] = count.get(it.source, 0) + 1
    w = np.array([1.0 / count[it.source] for it in items])
    for label in (0, 1):
        mask = np.array([it.label == label for it in items])
        w[mask] *= 0.5 / w[mask].sum()
    out: NDArray[np.float64] = w / w.sum()
    return out


def _degrade(frame: NDArray[np.uint8], rng: np.random.Generator) -> NDArray[np.uint8]:
    """Random downscale, blur, brightness change and re-compression, as re-uploads do."""
    h, w = frame.shape[:2]
    if rng.random() < 0.4:
        s = float(rng.uniform(0.35, 0.9))
        small = cv2.resize(
            frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA
        )
        frame = np.asarray(cv2.resize(small, (w, h)), np.uint8)
    if rng.random() < 0.25:
        frame = np.asarray(
            cv2.GaussianBlur(frame, (0, 0), float(rng.uniform(0.3, 1.5))), np.uint8
        )
    if rng.random() < 0.3:
        gain, lift = float(rng.uniform(0.75, 1.25)), float(rng.uniform(-20, 20))
        frame = np.asarray(cv2.convertScaleAbs(frame, alpha=gain, beta=lift), np.uint8)
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 92))]
        )
        if ok:
            frame = np.asarray(cv2.imdecode(buf, cv2.IMREAD_COLOR), np.uint8)
    return frame


def _crop(clip: NDArray[np.uint8], seed: int | None) -> NDArray[np.uint8]:
    """One clip cut to FRAMES frames at CROP size.

    With a seed: random speed, start, crop, flip and quality damage. The speed change
    stops "how much it moves" from giving the class away. A single frame stays single.
    """
    room = clip.shape[1] - CROP
    many = len(clip) > 1
    if seed is None:
        lo = room // 2
        x = window(clip, STRIDE) if many else clip
        return np.array(x[:, lo : lo + CROP, lo : lo + CROP])
    rng = np.random.default_rng(seed)
    if many:
        stride = int(rng.integers(1, 4))
        spare = len(clip) - 1 - stride * (FRAMES - 1)
        clip = window(clip, stride, int(rng.integers(0, max(spare, 0) + 1)))
    i, j = (int(v) for v in rng.integers(0, room + 1, 2))
    x = np.array(clip[:, i : i + CROP, j : j + CROP])
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    if many and rng.random() < 0.15:  # low frame rate sources repeat frames
        x = np.repeat(x[::2], 2, axis=0)
    state = int(rng.integers(0, 2**32))  # same damage on every frame of a clip
    return np.stack(
        [_degrade(np.ascontiguousarray(f), np.random.default_rng(state)) for f in x]
    )


_POOL = ThreadPoolExecutor(6)


def to_batch(
    clips: list[NDArray[np.uint8]], rng: np.random.Generator | None
) -> torch.Tensor:
    """List of (T, H, W, 3) -> (B, T, 3, CROP, CROP). Augments when `rng` is given."""
    seeds = [None if rng is None else int(rng.integers(0, 2**32)) for _ in clips]
    batch = torch.from_numpy(np.stack(list(_POOL.map(_crop, clips, seeds))))
    return batch.permute(0, 1, 4, 2, 3).float() / 255.0


@torch.no_grad()
def predict_logits(
    model: TraceNet, files: list[Path], stage: str = "finetune", batch: int = 16
) -> NDArray[np.float64]:
    """One logit per video. In stage "cnn" it is the mean of the frame logits."""
    model.eval()
    dev = device()
    out: list[float] = []
    for s in range(0, len(files), batch):
        x = to_batch([load(f) for f in files[s : s + batch]], None).to(dev)
        if stage == "cnn":
            logits = model.frame_logits(x.flatten(0, 1)).view(len(x), -1).mean(1)
        else:
            logits = model(x)
        out.extend(logits.cpu().tolist())
    return np.array(out, dtype=np.float64)


def _trainable(model: TraceNet, stage: str) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(True)
    if stage == "gru":
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]


def _epoch(
    model: TraceNet,
    stage: str,
    items: list[Item],
    files: list[Path],
    opt: torch.optim.Optimizer,
    cfg: TrainConfig,
    rng: np.random.Generator,
) -> float:
    model.train()
    if stage == "gru":
        model.encoder.eval()
    dev = device()
    loss_fn = nn.BCEWithLogitsLoss()
    order = rng.choice(len(items), size=len(items), p=source_weights(items))
    size = cfg.frame_batch if stage == "cnn" else cfg.batch_videos
    total = 0.0
    for s in range(0, len(order), size):
        idx = order[s : s + size]
        if stage == "cnn":  # one random frame per drawn video
            clips = []
            for i in idx:
                stored = load(files[i])
                clips.append(stored[[int(rng.integers(len(stored)))]])
        else:
            clips = [load(files[i]) for i in idx]
        x = to_batch(clips, rng).to(dev)
        y = torch.tensor([items[i].label for i in idx], dtype=torch.float32, device=dev)
        logits = model.frame_logits(x[:, 0]) if stage == "cnn" else model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss.item()) * len(idx)
    return total / len(order)


def _save(state: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(state, buf)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)


def train(
    model: TraceNet,
    train_set: tuple[list[Item], list[Path]],
    val_set: tuple[list[Item], list[Path]],
    ckpt: Path,
    cfg: TrainConfig = TrainConfig(),
    log: Callable[[str], None] = print,
) -> TraceNet:
    """Run the stages, keeping the best validation AUC of each. Resumes from `ckpt`."""
    items, files = train_set
    y_val = np.array([it.label for it in val_set[0]])
    dev = device()
    torch.manual_seed(cfg.seed)
    model.to(dev)
    state = (
        torch.load(ckpt, map_location=dev, weights_only=True) if ckpt.exists() else None
    )
    for n, stage in enumerate(STAGES):
        if state and n < state["stage"]:
            continue
        opt = torch.optim.AdamW(
            _trainable(model, stage), lr=cfg.lr[n], weight_decay=1e-2
        )
        start, best_auc, best_loss, stale = 0, -1.0, float("inf"), 0
        best = {k: v.clone() for k, v in model.state_dict().items()}
        if state and n == state["stage"]:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            start, stale = state["epoch"] + 1, state["stale"]
            best, best_auc, best_loss = state["best"], state["auc"], state["loss"]
        for ep in range(start, cfg.epochs[n]):
            if stale >= cfg.patience:
                break
            rng = np.random.default_rng([cfg.seed, n, ep])
            loss = _epoch(model, stage, items, files, opt, cfg, rng)
            logits = predict_logits(model, val_set[1], stage)
            auc = safe_auc(y_val, logits)
            val_loss = float(
                nn.functional.binary_cross_entropy_with_logits(
                    torch.from_numpy(logits), torch.from_numpy(y_val).double()
                )
            )
            # A small validation set ties on AUC often, so loss breaks ties.
            if auc > best_auc or (auc == best_auc and val_loss < best_loss):
                best_auc, best_loss, stale = auc, val_loss, 0
                best = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            log(
                f"{stage} epoch {ep + 1}/{cfg.epochs[n]} loss {loss:.4f} val_auc {auc:.3f}"
            )
            _save(
                {
                    "stage": n,
                    "epoch": ep,
                    "model": model.state_dict(),
                    "best": best,
                    "opt": opt.state_dict(),
                    "auc": best_auc,
                    "loss": best_loss,
                    "stale": stale,
                },  # fmt: skip
                ckpt,
            )
        model.load_state_dict(best)
    return model
