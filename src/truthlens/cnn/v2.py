"""CNN v2 heads over frozen per-frame EfficientNet-B0 embeddings.

v2a: mean-pool over frames + StandardScaler + LogisticRegression
     (regularization C chosen by inner source-grouped CV on the training fold only).
v2b: train-fold standardization + small projection + 1-layer GRU + mean pooling.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from truthlens.cnn.training import device
from truthlens.modeling.cv import safe_auc

C_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)


@dataclass(frozen=True)
class MeanPoolResult:
    model: Pipeline
    best_c: float
    inner_auc: float


def fit_meanpool_logistic(
    emb_train: NDArray[np.float32],
    y_train: NDArray[np.int_],
    groups_train: list[str],
    c_grid: tuple[float, ...] = C_GRID,
) -> MeanPoolResult:
    """Mean-pool (N, T, D) embeddings and fit logistic regression with inner grouped CV."""
    x_tr = emb_train.mean(axis=1).astype(np.float64)
    n_groups = len(set(groups_train))
    n_splits = min(3, n_groups)

    best_c = 1e-2
    best_auc = -1.0
    if n_splits >= 2:
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        splits = list(sgkf.split(x_tr, y_train, groups_train))
        for c_val in c_grid:
            aucs: list[float] = []
            for itr, iva in splits:
                if len(set(y_train[itr])) < 2 or len(set(y_train[iva])) < 2:
                    continue
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=c_val, max_iter=2000)),
                    ]
                )
                pipe.fit(x_tr[itr], y_train[itr])
                p_va = pipe.predict_proba(x_tr[iva])[:, 1]
                aucs.append(safe_auc(y_train[iva], p_va))
            if aucs:
                mean_auc = float(np.mean(aucs))
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_c = c_val

    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=best_c, max_iter=2000)),
        ]
    )
    final_pipe.fit(x_tr, y_train)
    return MeanPoolResult(model=final_pipe, best_c=best_c, inner_auc=best_auc)


def predict_meanpool_logistic(
    model: Pipeline, emb: NDArray[np.float32]
) -> NDArray[np.float64]:
    x = emb.mean(axis=1).astype(np.float64)
    probs: NDArray[np.float64] = model.predict_proba(x)[:, 1]
    return probs


class EmbeddingGRU(nn.Module):
    """Input (B, T, D) standardized frame embeddings; output (B,) logits (AI = 1)."""

    def __init__(
        self,
        input_dim: int,
        proj_dim: int = 64,
        hidden_dim: int = 32,
        dropout_in: float = 0.5,
        dropout_out: float = 0.5,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(dropout_in),
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=proj_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout_out),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.proj(x))
        pooled = h.mean(dim=1)
        out: torch.Tensor = self.head(pooled).squeeze(1)
        return out


@dataclass(frozen=True)
class TrainedGRU:
    model: EmbeddingGRU
    mean: NDArray[np.float32]
    std: NDArray[np.float32]


def _standardize(
    emb: NDArray[np.float32], mean: NDArray[np.float32], std: NDArray[np.float32]
) -> NDArray[np.float32]:
    return ((emb - mean) / std).astype(np.float32)


def train_gru(
    emb_train: NDArray[np.float32],
    y_train: NDArray[np.int_],
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 5e-2,
    seed: int = 0,
    log: Callable[[str], None] | None = None,
) -> TrainedGRU:
    """Fit an EmbeddingGRU on standardized (N, T, D) embeddings."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()

    # Standardize strictly using training-fold statistics.
    flat = emb_train.reshape(-1, emb_train.shape[-1])
    mean = flat.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(flat.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    x_tr = _standardize(emb_train, mean, std)

    model = EmbeddingGRU(input_dim=emb_train.shape[-1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(x_tr)
    idx = np.arange(n)
    for ep in range(epochs):
        model.train()
        rng.shuffle(idx)
        total = 0.0
        for s in range(0, n, batch_size):
            b = idx[s : s + batch_size]
            xb = torch.from_numpy(x_tr[b]).to(dev)
            yb = torch.from_numpy(y_train[b]).float().to(dev)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * len(b)
        sched.step()
        if log and (ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == epochs):
            log(f"epoch {ep + 1}/{epochs} loss {total / n:.4f}")
    return TrainedGRU(model=model, mean=mean, std=std)


@torch.no_grad()
def predict_gru(trained: TrainedGRU, emb: NDArray[np.float32]) -> NDArray[np.float64]:
    trained.model.eval()
    dev = device()
    x = _standardize(emb, trained.mean, trained.std)
    xb = torch.from_numpy(x).to(dev)
    logits = trained.model(xb)
    probs: NDArray[np.float64] = (
        torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)
    )
    return probs
