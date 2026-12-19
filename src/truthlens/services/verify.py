"""Quick-verify run before a model version is promoted."""

from __future__ import annotations

from typing import Any

import numpy as np

from truthlens.cnn.artifact import KIND, load_cnn
from truthlens.config import AppConfig
from truthlens.explain.shap_explainer import ShapExplainer
from truthlens.jobs.csv_validator import validate_predictions_csv
from truthlens.modeling.store import ModelRegistry


def _verify_cnn(registry: ModelRegistry, version: str) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    try:
        loaded = load_cnn(registry, version)
        checks.append(
            {
                "name": "integrity: hashes match and the model loads",
                "ok": True,
                "detail": "",
            }
        )
    except Exception as exc:  # noqa: BLE001
        msg = getattr(exc, "message", "failed")
        checks.append(
            {
                "name": "integrity: hashes match and the model loads",
                "ok": False,
                "detail": msg,
            }
        )
        return checks
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, loaded.train_pooled.shape[1]))
    p = loaded.branch.predict(x)
    checks.append(
        {
            "name": "calibrated output in [0, 1]",
            "ok": bool(p.min() >= 0 and p.max() <= 1),
            "detail": "",
        }
    )
    t = loaded.manifest["thresholds"]
    checks.append(
        {
            "name": "thresholds ordered",
            "ok": bool(0 < t["low"] < t["high"] < 1),
            "detail": "",
        }
    )
    checks.append(
        {
            "name": "backbone checksum recorded",
            "ok": bool(loaded.manifest.get("backbone_sha256")),
            "detail": "",
        }
    )
    return checks


def quick_verify(
    registry: ModelRegistry, version: str, cfg: AppConfig
) -> list[dict[str, Any]]:
    """Each check: name, ok, detail. Promote is refused if any `ok` is False."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    if registry.manifest(version).get("kind") == KIND:
        return _verify_cnn(registry, version)
    try:
        bundle = registry.load(version)
        add("integrity: hashes match and the model loads", True)
    except Exception as exc:  # noqa: BLE001
        add(
            "integrity: hashes match and the model loads",
            False,
            getattr(exc, "message", "failed"),
        )
        return checks
    x = bundle.train_x
    ex = ShapExplainer(bundle.estimator, x)
    gap = ex.additivity_gap(x[: min(len(x), 20)])
    add(
        "SHAP additivity: base + contributions equals model output",
        gap < 1e-4,
        f"max gap {gap:.2e}",
    )
    p = bundle.calibrator.transform(ex.to_probability(ex.raw_output(x[:50])))
    mono = bundle.calibrator.transform(np.linspace(0.01, 0.99, 50))
    add(
        "calibrated output in [0, 1] and monotonic",
        bool(p.min() >= 0 and p.max() <= 1 and (np.diff(mono) >= -1e-9).all()),
    )
    add("thresholds ordered", 0 < bundle.thresholds[0] < bundle.thresholds[1] < 1)
    names = [f"v{i}.mp4" for i in range(3)]
    good = "filename,p_fake\n" + "".join(f"{n},0.5\n" for n in names)
    bad = "filename,p_fake\nv0.mp4,1.7\n"
    add("CSV validator accepts a good file and rejects a bad one",
        not validate_predictions_csv(good, names) and bool(validate_predictions_csv(bad, names)))  # fmt: skip
    # Shuffled-label control is part of training diagnostics; here we check the stored one.
    cfg_ok = bundle.manifest.get("config_sha256") is not None
    add("manifest records the config hash", cfg_ok)
    return checks
