"""Versioned model registry. SHA-256 verified on every load; skops, never raw pickle."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import skops.io as sio
from numpy.typing import NDArray

from truthlens.errors import Conflict, IntegrityError, ModelUnavailable, NotFound
from truthlens.modeling.calibration import Calibrator


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ModelBundle:
    """Everything the detection service needs, loaded from one version folder."""

    version: str
    estimator: Any
    model_name: str
    features: list[str]
    calibrator: Calibrator
    thresholds: tuple[float, float]
    train_x: NDArray[np.float64]
    train_y: NDArray[np.int_]
    novelty: Any
    novelty_cut: float
    manifest: dict[str, Any]


class ModelRegistry:
    """models/vNNNN/{model.skops, extras.skops, manifest.json}, a `current` pointer
    holding the manifest hash, and an append-only audit log."""

    def __init__(self, root: Path) -> None:
        self._root = root

    # ---- listing -------------------------------------------------------
    def versions(self) -> list[str]:
        if not self._root.is_dir():
            return []
        return sorted(
            p.name for p in self._root.iterdir() if p.is_dir() and p.name[:1] == "v"
        )

    def next_version(self) -> str:
        nums = [int(v[1:]) for v in self.versions() if v[1:].isdigit()]
        return f"v{(max(nums) + 1 if nums else 1):04d}"

    def manifest(self, version: str) -> dict[str, Any]:
        path = self._root / version / "manifest.json"
        if version not in self.versions() or not path.exists():
            raise NotFound("Unknown model version.")
        data: dict[str, Any] = json.loads(path.read_text())
        return data

    # ---- writing -------------------------------------------------------
    def save(self, model: Any, extras: dict[str, Any], manifest: dict[str, Any]) -> str:
        """Create a new version; never overwrites an existing one."""
        version = self.next_version()
        folder = self._root / version
        folder.mkdir(parents=True, exist_ok=False)
        sio.dump(model, folder / "model.skops")
        sio.dump(extras, folder / "extras.skops")
        manifest = {
            **manifest,
            "version": version,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_sha256": sha256_file(folder / "model.skops"),
            "extras_sha256": sha256_file(folder / "extras.skops"),
        }
        (folder / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True)
        )
        self._log("saved", version)
        if not self.current():
            self.set_current(version, "first version")
        return version

    def _log(self, action: str, version: str, note: str = "") -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": action,
                 "version": version, "note": note}  # fmt: skip
        with (self._root / "audit.log").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def audit_log(self) -> list[dict[str, Any]]:
        path = self._root / "audit.log"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def current(self) -> str | None:
        ptr = self._root / "current"
        if not ptr.exists():
            return None
        parts = ptr.read_text().split()
        return parts[0] if parts else None

    def current_manifest(self) -> dict[str, Any]:
        """Manifest of the current version; raises ModelUnavailable when there is none."""
        cur = self.current()
        if cur is None:
            raise ModelUnavailable("No trained model is available yet.")
        return self.manifest(cur)

    def set_current(self, version: str, note: str = "") -> None:
        manifest_path = self._root / version / "manifest.json"
        if not manifest_path.exists():
            raise NotFound("Unknown model version.")
        previous = self.current()
        (self._root / "current").write_text(f"{version} {sha256_file(manifest_path)}\n")
        self._log("promote", version, f"from {previous}; {note}")

    def rollback(self) -> str:
        """Point `current` at the version that was current before the last promote."""
        promotes = [
            e for e in self.audit_log() if e["action"] in {"promote", "rollback"}
        ]
        if len(promotes) < 2:
            raise Conflict("There is no earlier version to roll back to.")
        prev = promotes[-1]["note"].split(";")[0].removeprefix("from ").strip()
        if prev not in self.versions():
            raise Conflict("The previous version is no longer available.")
        self.set_current(prev, "rollback")
        self._log("rollback", prev)
        return str(prev)

    # ---- loading -------------------------------------------------------
    def verify(self, version: str) -> dict[str, Any]:
        """Check manifest and artifact hashes; raise IntegrityError on any mismatch."""
        folder = self._root / version
        manifest = self.manifest(version)
        ptr = self._root / "current"
        if ptr.exists() and self.current() == version:
            expected = ptr.read_text().split()[1]
            if sha256_file(folder / "manifest.json") != expected:
                raise IntegrityError(
                    "The model manifest does not match its recorded hash."
                )
        for fname, key in (
            ("model.skops", "model_sha256"),
            ("extras.skops", "extras_sha256"),
        ):
            if sha256_file(folder / fname) != manifest.get(key):
                raise IntegrityError("A model file failed its integrity check.")
        return manifest

    def load(self, version: str | None = None) -> ModelBundle:
        version = version or self.current()
        if not version:
            raise ModelUnavailable("No trained model is available yet.")
        manifest = self.verify(version)
        folder = self._root / version
        # Safe to trust the types listed in the file: its hash was just verified.
        model_path, extras_path = folder / "model.skops", folder / "extras.skops"
        model = sio.load(model_path, trusted=sio.get_untrusted_types(file=model_path))
        extras = sio.load(
            extras_path, trusted=sio.get_untrusted_types(file=extras_path)
        )
        return ModelBundle(
            version=version,
            estimator=model,
            model_name=manifest["model_name"],
            features=list(manifest["features"]),
            calibrator=Calibrator.from_dict(manifest["calibrator"]),
            thresholds=(manifest["thresholds"]["low"], manifest["thresholds"]["high"]),
            train_x=np.asarray(extras["train_x"], dtype=np.float64),
            train_y=np.asarray(extras["train_y"], dtype=int),
            novelty=extras["novelty"],
            novelty_cut=float(extras["novelty_cut"]),
            manifest=manifest,
        )
