"""Infer a `group_id` per video so near-identical sources never straddle a split."""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

_STEM_RE = re.compile(r"[\d_\-\s.()]+")


class UnionFind:
    def __init__(self, n: int) -> None:
        self._p = list(range(n))

    def find(self, x: int) -> int:
        while self._p[x] != x:
            self._p[x] = self._p[self._p[x]]
            x = self._p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self._p[self.find(a)] = self.find(b)


def filename_stem(name: str) -> str:
    """'Reel_Cyber 12 (3).mp4' -> 'reelcyber'. Digits and separators dropped."""
    base = name.rsplit(".", 1)[0]
    return _STEM_RE.sub("", base).lower() or "x"


def _numeric_frame(meta: pd.DataFrame) -> np.ndarray:
    cols = [c for c in ("duration_s", "fps", "width", "height") if c in meta]
    cols += [c for c in meta.columns if c.startswith("color_")]
    x = meta[cols].astype(float).to_numpy()
    codec = (
        pd.get_dummies(meta["codec"]).astype(float).to_numpy()
        if "codec" in meta
        else None
    )
    if codec is not None:
        x = np.hstack([x, codec])
    return np.asarray(StandardScaler().fit_transform(x))


def infer_groups(
    meta: pd.DataFrame,
    method: str,
    n_groups: int,
    seed: int,
    duplicate_pairs: Iterable[tuple[int, int]] = (),
    manual: dict[str, str] | None = None,
) -> np.ndarray:
    """Return an integer group id per row of `meta` (columns: name, metadata, colours).

    Near-duplicate pairs are always merged into one group.
    """
    n = len(meta)
    raw: np.ndarray | None = None
    if method == "manual" and manual is not None:
        raw = pd.Series(
            [manual.get(nm, f"solo-{i}") for i, nm in enumerate(meta["name"])]
        ).factorize()[0]
    elif method == "filename":
        stems = pd.Series([filename_stem(nm) for nm in meta["name"]]).factorize()[0]
        if len(set(stems.tolist())) >= 3:  # one shared stem tells us nothing
            raw = stems
    if raw is None:
        k = max(2, min(n_groups, n // 4 if n >= 8 else 2))
        raw = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(
            _numeric_frame(meta)
        )
    uf = UnionFind(n)
    first_of: dict[int, int] = {}
    for i, g in enumerate(raw):
        if int(g) in first_of:
            uf.union(i, first_of[int(g)])
        else:
            first_of[int(g)] = i
    for a, b in duplicate_pairs:
        uf.union(a, b)
    roots = [uf.find(i) for i in range(n)]
    return np.asarray(pd.Series(roots).factorize()[0], dtype=int)
