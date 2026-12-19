"""Store the trained CNN-embedding classifier in the shared model registry.

Same layout, hash checks, promote and rollback history as every other model; the
manifest's `kind` tells the app which service to build. Nothing is loaded before
its SHA-256 is verified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import skops.io as sio
from numpy.typing import NDArray

from truthlens.cnn.v3 import FittedLinearBranch, PlattParams
from truthlens.errors import ModelUnavailable
from truthlens.modeling.store import ModelRegistry

KIND = "cnn_embedding"


def save_cnn(
    registry: ModelRegistry,
    branch: FittedLinearBranch,
    train_pooled: NDArray[np.float64],
    manifest: dict[str, Any],
) -> str:
    platt = branch.platt
    full = {
        **manifest,
        "kind": KIND,
        "best_alpha": branch.best_alpha,
        "inner_auc": branch.inner_auc,
        "platt": None if platt is None else {"a": platt.a, "b": platt.b},
    }
    return registry.save(branch.pipe, {"train_pooled": train_pooled}, full)


@dataclass
class LoadedCnn:
    version: str
    branch: FittedLinearBranch
    train_pooled: NDArray[np.float64]
    manifest: dict[str, Any]


def current_kind(registry: ModelRegistry) -> str | None:
    """`kind` of the current model, or None when there is none."""
    try:
        return str(registry.current_manifest().get("kind", "features"))
    except ModelUnavailable:
        return None


def load_cnn(registry: ModelRegistry, version: str | None = None) -> LoadedCnn:
    version = version or registry.current()
    if not version:
        raise ModelUnavailable("No trained model is available yet.")
    manifest = registry.verify(version)  # raises IntegrityError on any mismatch
    folder = registry._root / version  # noqa: SLF001 - same package family
    model_path, extras_path = folder / "model.skops", folder / "extras.skops"
    pipe = sio.load(model_path, trusted=sio.get_untrusted_types(file=model_path))
    extras = sio.load(extras_path, trusted=sio.get_untrusted_types(file=extras_path))
    p = manifest.get("platt")
    branch = FittedLinearBranch(
        pipe=pipe,
        best_alpha=float(manifest["best_alpha"]),
        inner_auc=float(manifest.get("inner_auc", float("nan"))),
        platt=None if p is None else PlattParams(a=float(p["a"]), b=float(p["b"])),
    )
    return LoadedCnn(
        version, branch, np.asarray(extras["train_pooled"], dtype=np.float64), manifest
    )
