"""Calibration, confusion matrices and the usual scores, from unseen videos only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    log_loss,
    matthews_corrcoef,
    roc_curve,
)

from truthlens.cnnrnn.data import Item  # noqa: E402
from truthlens.modeling.curves import verdict_counts  # noqa: E402
from truthlens.modeling.cv import safe_auc  # noqa: E402


@dataclass(frozen=True)
class Platt:
    a: float
    b: float

    def __call__(self, logits: NDArray[np.float64]) -> NDArray[np.float64]:
        out: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-(self.a * logits + self.b)))
        return out


def fit_platt(logits: NDArray[np.float64], y: NDArray[np.int_]) -> Platt:
    """Fit on validation videos. Falls back to the identity if it cannot."""
    if len(set(y.tolist())) < 2:
        return Platt(1.0, 0.0)
    lr = LogisticRegression(C=1.0).fit(logits.reshape(-1, 1), y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return Platt(a, b) if a > 0 else Platt(1.0, 0.0)


def _equal_error_rate(y: NDArray[np.int_], p: NDArray[np.float64]) -> float:
    """The error rate at the cut-off where both kinds of mistake are equally common."""
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    return float(np.interp(0.0, fpr + tpr - 1.0, fpr))


def report(
    y: NDArray[np.int_], p: NDArray[np.float64], low: float, high: float
) -> dict[str, Any]:
    """Rows are the truth (real, AI). "AI" is the positive class at 0.5."""
    pred = (p >= 0.5).astype(int)
    cm = [[int(((y == t) & (pred == q)).sum()) for q in (0, 1)] for t in (0, 1)]
    (tn, fp), (fn, tp) = cm
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    both = precision + recall
    two = len(set(y.tolist())) == 2  # several scores need both real and AI videos
    specificity = tn / (tn + fp) if tn + fp else 0.0
    verdicts = verdict_counts(y, p, low, high).tolist()
    decided = sum(row[0] + row[2] for row in verdicts)
    right = verdicts[0][0] + verdicts[1][2]
    return {
        "n": len(y),
        "confusion": cm,
        "verdicts": verdicts,
        "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / both if both else 0.0,
        "auc": safe_auc(y, p) if two else None,
        "specificity": specificity if two else None,
        "false_positive_rate": 1.0 - specificity if two else None,
        "false_negative_rate": 1.0 - recall if two else None,
        "balanced_accuracy": (recall + specificity) / 2 if two else None,
        "mcc": float(matthews_corrcoef(y, pred)) if two else None,
        "pr_auc": float(average_precision_score(y, p)) if two else None,
        "eer": _equal_error_rate(y, p) if two else None,
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "decided_share": decided / len(y) if len(y) else 0.0,
        "decided_accuracy": right / decided if decided else None,
    }


def by_source(items: list[Item], p: NDArray[np.float64]) -> dict[str, Any]:
    """Share of each source's videos called correctly at 0.5."""
    hits: dict[str, list[bool]] = {}
    for it, q in zip(items, p, strict=True):
        hits.setdefault(it.source, []).append((q >= 0.5) == bool(it.label))
    return {s: {"n": len(h), "correct": sum(h) / len(h)} for s, h in hits.items()}


def plot(result: dict[str, Any], title: str, path: Path) -> None:
    """Both matrices side by side."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    panels = (
        (np.array(result["confusion"]), ["real", "AI"], "at 0.5"),
        (np.array(result["verdicts"]), ["real", "uncertain", "AI"], "verdicts"),
    )
    for ax, (counts, cols, name) in zip(axes, panels, strict=True):
        ax.imshow(counts, cmap="Blues")
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks([0, 1], ["truly real", "truly AI"])
        ax.set_title(f"{title}, {name}", fontsize=9)
        top = counts.max() or 1
        for r in range(counts.shape[0]):
            for c in range(counts.shape[1]):
                ax.text(c, r, str(counts[r, c]), ha="center", va="center",
                        color="white" if counts[r, c] > top / 2 else "black")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
