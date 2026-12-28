"""TraceNet: our own video classifier. Every weight starts random; nothing is downloaded.

Two encoders look at each frame: one at the picture, one at its noise residual, where
generators leave traces. A GRU reads the frame features together with how they changed
since the previous frame, and attention decides which moments count.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional

from truthlens.cnn.model import FrameCNN


def residual(x: torch.Tensor) -> torch.Tensor:
    """Each pixel minus its neighbourhood mean: flat colour vanishes, noise remains."""
    mean = functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    return (x - mean) * 8.0


class Encoder(nn.Module):
    """(N, 3, H, W) frames -> (N, features)."""

    def __init__(self, width: int, trace_width: int) -> None:
        super().__init__()
        self.appearance = FrameCNN(width=width).features
        self.trace = FrameCNN(width=trace_width).features
        self.features = 8 * (width + trace_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.appearance(x - 0.5).mean(dim=(2, 3))
        t = self.trace(residual(x)).mean(dim=(2, 3))
        return torch.cat([a, t], dim=1)


class TraceNet(nn.Module):
    """Input (B, T, 3, H, W) floats in [0, 1]; output (B,) logits (AI = positive)."""

    def __init__(
        self,
        width: int = 24,
        trace_width: int = 16,
        hidden: int = 96,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.config = {"width": width, "trace_width": trace_width, "hidden": hidden}
        self.encoder = Encoder(width, trace_width)
        n = self.encoder.features
        self.frame_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n, 1))
        self.mix = nn.Sequential(nn.Linear(2 * n, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def frame_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Stage 1: score single frames, (N, 3, H, W) -> (N,)."""
        out: torch.Tensor = self.frame_head(self.encoder(x)).squeeze(1)
        return out

    def _states(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """GRU states (B, T, hidden) and their attention weights (B, T)."""
        b, t = x.shape[:2]
        f = self.encoder(x.flatten(0, 1)).view(b, t, -1)
        change = f - torch.cat([f[:, :1], f[:, :-1]], dim=1)
        h, _ = self.gru(self.mix(torch.cat([f, change], dim=2)))
        return h, torch.softmax(self.score(h).squeeze(2), dim=1)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        return self._states(x)[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = self._states(x)
        out: torch.Tensor = self.head((h * w.unsqueeze(2)).sum(dim=1)).squeeze(1)
        return out
