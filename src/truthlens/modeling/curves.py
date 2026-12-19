"""ROC, calibration and verdict-confusion plots from out-of-fold predictions only.

Every point comes from a video the model did not see while it was fitted, so the
curves are honest estimates and never a picture of the training fit.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

FIGURE_NAMES = ("roc.png", "calibration.png", "verdict_confusion.png")


def verdict_counts(
    y: NDArray[np.int_], p: NDArray[np.float64], low: float, high: float
) -> NDArray[np.int_]:
    """2x3 counts: rows real/AI, columns likely real / uncertain / likely AI."""
    col = np.where(p < low, 0, np.where(p > high, 2, 1))
    out = np.zeros((2, 3), dtype=int)
    for row in (0, 1):
        for c in (0, 1, 2):
            out[row, c] = int(((y == row) & (col == c)).sum())
    return out


def _roc(
    y: NDArray[np.int_],
    p: NDArray[np.float64],
    auc: tuple[float, float, float],
    path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(
        fpr, tpr, lw=2, label=f"AUC {auc[0]:.2f} (95% CI {auc[1]:.2f}-{auc[2]:.2f})"
    )
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="chance (0.50)")
    ax.set_xlabel("False positive rate (real called AI)")
    ax.set_ylabel("True positive rate (AI caught)")
    ax.set_title("ROC, out-of-fold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _calibration(bins: list[dict[str, float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect")
    xs = [(b["lo"] + b["hi"]) / 2 for b in bins if b["n"] > 0]
    ys = [b["observed_fake"] for b in bins if b["n"] > 0]
    ns = [int(b["n"]) for b in bins if b["n"] > 0]
    ax.plot(xs, ys, "o-", lw=2, label="observed")
    for x, yv, n in zip(xs, ys, ns, strict=True):
        ax.annotate(f"n={n}", (x, yv), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7)  # fmt: skip
    ax.set_xlabel("Predicted p_fake (calibrated)")
    ax.set_ylabel("Observed share that is AI")
    ax.set_title("Calibration, out-of-fold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _confusion(counts: NDArray[np.int_], low: float, high: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.imshow(counts, cmap="Blues")
    ax.set_xticks(
        [0, 1, 2],
        [f"likely real\n(<{low:.2f})", "uncertain", f"likely AI\n(>{high:.2f})"],
        fontsize=8,
    )
    ax.set_yticks([0, 1], ["truly real", "truly AI"], fontsize=8)
    top = counts.max() or 1
    for r in range(2):
        for c in range(3):
            ax.text(c, r, str(counts[r, c]), ha="center", va="center",
                    color="white" if counts[r, c] > top / 2 else "black")  # fmt: skip
    ax.set_title("Verdicts vs truth, out-of-fold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_curves(
    y: NDArray[np.int_],
    oof: NDArray[np.float64],
    cal_oof: NDArray[np.float64],
    bins: list[dict[str, float]],
    auc: tuple[float, float, float],
    thresholds: tuple[float, float],
    fig_dir: Path,
) -> list[str]:
    """Write the three PNGs into `fig_dir` and return their names."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    _roc(y, oof, auc, fig_dir / FIGURE_NAMES[0])
    _calibration(bins, fig_dir / FIGURE_NAMES[1])
    _confusion(
        verdict_counts(y, cal_oof, *thresholds), *thresholds, fig_dir / FIGURE_NAMES[2]
    )
    return list(FIGURE_NAMES)
