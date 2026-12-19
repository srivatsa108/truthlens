"""Save and load the trained CNN-embedding classifier with integrity checks.

Layout: <root>/vNNNN/{model.skops, manifest.json}. The manifest records the SHA-256
of the model file, the Platt parameters, the verdict thresholds and the validation
numbers; the file is verified before it is loaded. Nothing is unpickled unchecked.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import skops.io as sio

from truthlens.cnn.v3 import FittedLinearBranch, PlattParams
from truthlens.errors import IntegrityError, ModelUnavailable
from truthlens.modeling.store import sha256_file


def _versions(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name[1:].isdigit())


def save_branch(
    root: Path, branch: FittedLinearBranch, manifest: dict[str, Any]
) -> str:
    """Write a new version (never overwrites) and return its name."""
    nums = [int(v[1:]) for v in _versions(root)]
    version = f"v{(max(nums) + 1 if nums else 1):04d}"
    folder = root / version
    folder.mkdir(parents=True, exist_ok=False)
    sio.dump(branch.pipe, folder / "model.skops")
    platt = branch.platt
    full = {
        **manifest,
        "version": version,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_sha256": sha256_file(folder / "model.skops"),
        "best_alpha": branch.best_alpha,
        "platt": None if platt is None else {"a": platt.a, "b": platt.b},
    }
    (folder / "manifest.json").write_text(json.dumps(full, indent=2, sort_keys=True))
    return version


@dataclass
class LoadedBranch:
    version: str
    branch: FittedLinearBranch
    manifest: dict[str, Any]


def load_branch(root: Path, version: str | None = None) -> LoadedBranch:
    versions = _versions(root)
    if not versions:
        raise ModelUnavailable("No trained model is available yet.")
    version = version or versions[-1]
    folder = root / version
    manifest_path, model_path = folder / "manifest.json", folder / "model.skops"
    if not manifest_path.is_file() or not model_path.is_file():
        raise ModelUnavailable("No trained model is available yet.")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    if sha256_file(model_path) != manifest.get("model_sha256"):
        raise IntegrityError("A model file failed its integrity check.")
    pipe = sio.load(model_path, trusted=sio.get_untrusted_types(file=model_path))
    p = manifest.get("platt")
    branch = FittedLinearBranch(
        pipe=pipe,
        best_alpha=float(manifest["best_alpha"]),
        inner_auc=float(manifest.get("inner_auc", float("nan"))),
        platt=None if p is None else PlattParams(a=float(p["a"]), b=float(p["b"])),
    )
    return LoadedBranch(version, branch, manifest)
