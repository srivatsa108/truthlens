"""Heads over frozen frame embeddings: (a) mean-pool + logistic, (b) small GRU."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

Emb = NDArray[np.float32]  # (videos, frames, dim)
Probs = NDArray[np.float64]


class MeanPoolLogistic:
    """v2a: average the frame embeddings, then a strongly regularised logistic."""

    def __init__(self, c: float = 0.01, seed: int = 0) -> None:
        self._pipe = Pipeline(
            [
                ("scale", StandardScaler()),
                ("lr", LogisticRegression(C=c, max_iter=2000, random_state=seed)),
            ]
        )

    def fit(self, x: Emb, y: NDArray[np.int_]) -> MeanPoolLogistic:
        self._pipe.fit(x.mean(axis=1), y)
        return self

    def predict(self, x: Emb) -> Probs:
        return np.asarray(self._pipe.predict_proba(x.mean(axis=1))[:, 1])


class _GruNet(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(dim, hidden), nn.ReLU()
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.proj(x))
        out: torch.Tensor = self.out(h[:, -1]).squeeze(1)
        return out


class GruHead:
    """v2b: small GRU over the ordered frame embeddings (hidden 32, heavy dropout)."""

    def __init__(self, hidden: int = 32, epochs: int = 40, seed: int = 0) -> None:
        self._hidden, self._epochs, self._seed = hidden, epochs, seed
        self._net: _GruNet | None = None
        self._mu: Emb | None = None
        self._sd: Emb | None = None

    def fit(self, x: Emb, y: NDArray[np.int_]) -> GruHead:
        torch.manual_seed(self._seed)
        self._mu = x.reshape(-1, x.shape[-1]).mean(axis=0)
        self._sd = x.reshape(-1, x.shape[-1]).std(axis=0) + 1e-6
        xt = torch.from_numpy((x - self._mu) / self._sd)
        yt = torch.from_numpy(y).float()
        net = _GruNet(x.shape[-1], self._hidden, 0.5)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=5e-2)
        loss_fn = nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(self._seed)
        for _ in range(self._epochs):
            net.train()
            perm = torch.randperm(len(xt), generator=g)
            for s in range(0, len(xt), 16):
                b = perm[s : s + 16]
                loss = loss_fn(net(xt[b]), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self._net = net.eval()
        return self

    @torch.no_grad()
    def predict(self, x: Emb) -> Probs:
        assert self._net is not None and self._mu is not None and self._sd is not None
        xt = torch.from_numpy((x - self._mu) / self._sd)
        return np.asarray(torch.sigmoid(self._net(xt)).numpy(), dtype=np.float64)
