"""Label sources: where the labels come from. Hidden OS files are ignored."""

from __future__ import annotations

import csv
from pathlib import Path

from truthlens.domain.interfaces import LabeledVideo, LabelIssues

IGNORED_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}


def is_hidden(name: str) -> bool:
    return name in IGNORED_NAMES or name.startswith(("._", "."))


def list_videos(folder: Path, extensions: list[str]) -> list[Path]:
    """Sorted video files (non-recursive), skipping hidden and non-allowlisted."""
    exts = {e.lower().lstrip(".") for e in extensions}
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and not is_hidden(p.name)
        and p.suffix.lower().lstrip(".") in exts
    )


class FolderLabelSource:
    """Training layout: the folder decides the label (real = 0, fake = 1)."""

    def __init__(self, real_dir: Path, fake_dir: Path, extensions: list[str]) -> None:
        self._real, self._fake, self._ext = real_dir, fake_dir, extensions

    def labeled(self) -> list[LabeledVideo]:
        out = [LabeledVideo(p, p.name, 0) for p in list_videos(self._real, self._ext)]
        out += [LabeledVideo(p, p.name, 1) for p in list_videos(self._fake, self._ext)]
        return out

    def issues(self) -> LabelIssues:
        return LabelIssues([], [])


class CsvLabelSource:
    """Sample layout: labels.csv with columns filename,label,label_id."""

    def __init__(self, root: Path, extensions: list[str]) -> None:
        self._root, self._ext = root, extensions

    def _rows(self) -> list[dict[str, str]]:
        csv_path = self._root / "labels.csv"
        if not csv_path.exists():
            return []
        with csv_path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def labeled(self) -> list[LabeledVideo]:
        out: list[LabeledVideo] = []
        for row in self._rows():
            rel = row["filename"]
            path = (self._root / rel).resolve()
            if not path.is_file() or not path.is_relative_to(self._root.resolve()):
                continue
            label = 1 if row.get("label", "").strip().lower() == "ai" else 0
            if "label_id" in row and row["label_id"].strip() in {"0", "1"}:
                label = int(row["label_id"])
            out.append(LabeledVideo(path, Path(rel).name, label))
        return out

    def issues(self) -> LabelIssues:
        root = self._root.resolve()
        listed = {(root / r["filename"]).resolve() for r in self._rows()}
        missing = sorted(
            r["filename"] for r in self._rows() if not (root / r["filename"]).is_file()
        )
        on_disk = (
            {
                p.resolve()
                for sub in root.iterdir()
                if sub.is_dir() and not is_hidden(sub.name)
                for p in list_videos(sub, self._ext)
            }
            if root.is_dir()
            else set()
        )
        unlisted = sorted(str(p.relative_to(root)) for p in on_disk - listed)
        return LabelIssues(missing, unlisted)
