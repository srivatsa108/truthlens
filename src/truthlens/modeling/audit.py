"""Data audit: metadata, quarantine, duplicates, groups, and the shortcut check."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from truthlens.config import AppConfig  # noqa: E402
from truthlens.docs_util import md_table, update_section  # noqa: E402
from truthlens.domain.interfaces import LabeledVideo  # noqa: E402
from truthlens.errors import TruthLensError  # noqa: E402
from truthlens.features.pipeline import file_sha256  # noqa: E402
from truthlens.ingest.probe import probe  # noqa: E402
from truthlens.modeling.cv import cross_val_oof, grouped_splits, mean_std  # noqa: E402
from truthlens.modeling.grouping import infer_groups  # noqa: E402

PHASH_MAX_DISTANCE = 3
META_COLS = ["log_bitrate", "log_size", "fps", "duration_s", "width", "height"]


def _middle_frame(path: Path, n_frames: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(n_frames // 2, 0))
        ok, frame = cap.read()
    finally:
        cap.release()
    return frame if ok else None


def audit_one(item: LabeledVideo, key: str, timeout_s: int) -> dict[str, Any]:
    """Facts for one file. Unreadable files come back with `error` set."""
    row: dict[str, Any] = {"key": key, "name": item.name, "label": item.label}
    try:
        meta = probe(item.path, timeout_s)
        frame = _middle_frame(item.path, meta.n_frames)
        if frame is None:
            raise TruthLensError("The video could not be decoded.")
        small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
        row.update(asdict(meta))
        row["sha256"] = file_sha256(item.path)
        row["phash"] = str(
            imagehash.phash(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        )
        for i, c in enumerate("bgr"):
            row[f"color_mean_{c}"] = float(small[..., i].mean())
            row[f"color_std_{c}"] = float(small[..., i].std())
        row["log_bitrate"] = float(np.log(max(meta.bitrate, 1.0)))
        row["log_size"] = float(np.log(max(meta.size_bytes, 1)))
        row["duration_s"] = meta.duration_s
    except TruthLensError as exc:
        row["error"] = exc.message
    except Exception:  # noqa: BLE001
        row["error"] = "The video could not be read."
    return row


def find_duplicates(rows: list[dict[str, Any]]) -> list[tuple[int, int, str]]:
    """Exact (hash) and near (perceptual hash) duplicate pairs, as row indices."""
    pairs: list[tuple[int, int, str]] = []
    hashes = [imagehash.hex_to_hash(r["phash"]) for r in rows]
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows[i]["sha256"] == rows[j]["sha256"]:
                pairs.append((i, j, "exact"))
            elif hashes[i] - hashes[j] <= PHASH_MAX_DISTANCE:
                pairs.append((i, j, "near"))
    return pairs


def metadata_only_scores(
    df: pd.DataFrame, groups: np.ndarray, cfg: AppConfig
) -> dict[str, dict[str, float]]:
    """Shortcut check: can file metadata alone separate real from fake?"""
    x = df[META_COLS].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    n_splits = min(cfg.cv.n_splits, int(min(np.bincount(y))), len(set(groups.tolist())))
    reps = grouped_splits(y, groups, max(n_splits, 2), 2, cfg.cv.seed)
    out: dict[str, dict[str, float]] = {}
    models: dict[str, Any] = {
        "logistic": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=4, random_state=cfg.cv.seed, n_jobs=-1
        ),
    }
    for name, factory in models.items():
        _, folds = cross_val_oof(factory, x, y, reps)
        m, s = mean_std(folds)
        out[name] = {"auc_mean": m, "auc_std": s}
    return out


def _figures(df: pd.DataFrame, groups: np.ndarray, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for col, label in (
        ("bitrate", "Bitrate (bit/s)"),
        ("size_bytes", "File size (bytes)"),
    ):
        fig, ax = plt.subplots(figsize=(5, 3))
        for lab, nm in ((0, "real"), (1, "AI")):
            ax.hist(df.loc[df["label"] == lab, col], bins=20, alpha=0.6, label=nm)
        ax.set_xlabel(label)
        ax.set_ylabel("videos")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / f"audit_{col}.png", dpi=110)
        plt.close(fig)
        names.append(f"audit_{col}.png")
    fig, ax = plt.subplots(figsize=(5, 3))
    sizes = pd.Series(groups).value_counts().sort_values(ascending=False)
    ax.bar(range(len(sizes)), sizes.to_numpy())
    ax.set_xlabel("group (sorted)")
    ax.set_ylabel("videos")
    fig.tight_layout()
    fig.savefig(fig_dir / "audit_group_sizes.png", dpi=110)
    plt.close(fig)
    names.append("audit_group_sizes.png")
    return names


def run_audit(
    training: list[LabeledVideo],
    sample: list[LabeledVideo],
    cfg: AppConfig,
    work_dir: Path,
    docs_dir: Path,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Run the full audit and write work/audit.json, work/groups.csv and the docs."""
    tasks = [(it, f"{'fake' if it.label else 'real'}/{it.name}") for it in training]
    tasks += [(it, f"sample/{it.path.parent.name}/{it.name}") for it in sample]
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [
            pool.submit(audit_one, it, key, cfg.limits.ffprobe_timeout_s)
            for it, key in tasks
        ]
        for i, fut in enumerate(futures):
            if cancelled and cancelled():
                for f in futures:
                    f.cancel()
                raise TruthLensError("Cancelled.")
            rows.append(fut.result())
            if progress:
                progress(
                    (i + 1) / len(futures) * 0.9, f"audited {i + 1}/{len(futures)}"
                )
    quarantined = [
        {"key": r["key"], "reason": r["error"]} for r in rows if "error" in r
    ]
    good = [r for r in rows if "error" not in r]
    train_rows = [r for r in good if not r["key"].startswith("sample/")]
    sample_rows = [r for r in good if r["key"].startswith("sample/")]
    df = pd.DataFrame(train_rows)
    result: dict[str, Any] = {
        "n_training": len(train_rows),
        "n_sample": len(sample_rows),
        "quarantined": quarantined,
        "class_counts": {"real": int((df["label"] == 0).sum()) if len(df) else 0,
                         "fake": int((df["label"] == 1).sum()) if len(df) else 0},
    }  # fmt: skip
    if len(df) >= 8:
        dups_all = find_duplicates(good)
        index = {r["key"]: i for i, r in enumerate(good)}
        tindex = [index[k] for k in df["key"]]
        pos_in_train = {gi: ti for ti, gi in enumerate(tindex)}
        pair_in_train = [
            (pos_in_train[a], pos_in_train[b])
            for a, b, _ in dups_all
            if a in pos_in_train and b in pos_in_train
        ]
        groups = infer_groups(
            df, cfg.cv.grouping, cfg.cv.n_groups, cfg.cv.seed, pair_in_train
        )
        df["group_id"] = groups
        overlap = [
            {"a": good[a]["key"], "b": good[b]["key"], "kind": k}
            for a, b, k in dups_all
            if good[a]["key"].startswith("sample/")
            != good[b]["key"].startswith("sample/")
        ]
        within = [
            {"a": good[a]["key"], "b": good[b]["key"], "kind": k}
            for a, b, k in dups_all
            if good[a]["key"].startswith("sample/")
            == good[b]["key"].startswith("sample/")
        ]
        result["duplicates_within"] = within
        result["sample_training_overlap"] = overlap
        result["n_groups"] = int(len(set(groups.tolist())))
        result["group_sizes"] = sorted(
            pd.Series(groups).value_counts().tolist(), reverse=True
        )
        result["metadata_only"] = metadata_only_scores(df, groups, cfg)
        result["summary"] = {
            col: {
                "real": [
                    float(df.loc[df.label == 0, col].mean()),
                    float(df.loc[df.label == 0, col].std()),
                ],
                "fake": [
                    float(df.loc[df.label == 1, col].mean()),
                    float(df.loc[df.label == 1, col].std()),
                ],
            }
            for col in ("duration_s", "fps", "width", "height", "bitrate", "size_bytes")
        }
        result["codecs"] = {
            str(k): int(v) for k, v in df["codec"].value_counts().items()
        }
        figs = _figures(df, groups, docs_dir / "figures")
        group_cols = ["key", "name", "label", "group_id"]
        work_dir.mkdir(parents=True, exist_ok=True)
        df[group_cols].to_csv(work_dir / "groups.csv", index=False)
        df.drop(columns=["phash", "sha256"]).to_csv(
            work_dir / "audit_table.csv", index=False
        )
        result["figures"] = figs
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "audit.json").write_text(json.dumps(result, indent=2))
    write_audit_docs(result, docs_dir / "EVALUATION.md")
    if progress:
        progress(1.0, "audit complete")
    return result


def write_audit_docs(r: dict[str, Any], path: Path) -> None:
    lines = [
        "## 1. Data audit",
        "",
        f"- Training videos readable: **{r['n_training']}** "
        f"(real {r['class_counts']['real']}, AI {r['class_counts']['fake']}).",
        f"- Sample videos readable: {r['n_sample']}.",
        f"- Quarantined (unreadable, excluded automatically): **{len(r['quarantined'])}**.",
    ]
    for q in r["quarantined"][:20]:
        lines.append(f"  - `{q['key']}`: {q['reason']}")
    if "metadata_only" in r:
        lines += [
            f"- Groups inferred: **{r['n_groups']}**; largest group sizes {r['group_sizes'][:8]}.",
            f"- Exact or near duplicates inside a set: {len(r['duplicates_within'])}; "
            f"sample/training overlap: {len(r['sample_training_overlap'])}.",
            "",
            "### Shortcut check: metadata-only model (grouped CV, ROC-AUC mean ± std)",
            "",
            md_table(
                ["model", "ROC-AUC mean", "std"],
                [
                    [k, v["auc_mean"], v["auc_std"]]
                    for k, v in r["metadata_only"].items()
                ],
            ),
            "",
            "Reading it: an AUC well above 0.5 means file metadata alone separates the "
            "classes. That is a shortcut, not evidence of detecting AI. The primary model "
            "therefore uses content features only; metadata appears only in the baseline "
            "and an ablation.",
            "",
            "### Per-class summary (mean, std)",
            "",
            md_table(
                ["field", "real", "AI"],
                [
                    [
                        k,
                        f"{v['real'][0]:.4g} ± {v['real'][1]:.3g}",
                        f"{v['fake'][0]:.4g} ± {v['fake'][1]:.3g}",
                    ]
                    for k, v in r["summary"].items()
                ],
            ),
            "",
            f"Codecs: {r['codecs']}",
        ]
    update_section(path, "audit", "\n".join(lines), "# Evaluation")
