"""Keep TraceNet in the shared model registry: hash-checked, with rollback history.

Weights are stored as plain arrays, and nothing is loaded before its SHA-256 matches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import skops.io as sio
import torch

from truthlens.cnnrnn.model import TraceNet
from truthlens.errors import ModelUnavailable
from truthlens.modeling.store import ModelRegistry

KIND = "tracenet"


def save_tracenet(
    registry: ModelRegistry, model: TraceNet, manifest: dict[str, Any]
) -> str:
    weights = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
    return registry.save(
        weights, {}, {**manifest, "kind": KIND, "config": model.config}
    )


@dataclass
class LoadedTraceNet:
    version: str
    model: TraceNet
    manifest: dict[str, Any]


def current_kind(registry: ModelRegistry) -> str | None:
    """`kind` of the current model, or None when there is none."""
    try:
        return str(registry.current_manifest().get("kind", "features"))
    except ModelUnavailable:
        return None


def load_tracenet(
    registry: ModelRegistry, version: str | None = None
) -> LoadedTraceNet:
    version = version or registry.current()
    if not version:
        raise ModelUnavailable("No trained model is available yet.")
    manifest = registry.verify(version)  # raises IntegrityError on any mismatch
    path = registry._root / version / "model.skops"  # noqa: SLF001 - same package family
    weights = sio.load(path, trusted=sio.get_untrusted_types(file=path))
    model = TraceNet(**manifest["config"])
    model.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
    return LoadedTraceNet(version, model.eval(), manifest)
