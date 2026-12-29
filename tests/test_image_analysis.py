"""Image upload validation, API endpoint, and TraceNet still-image scoring."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from tests.conftest import USER_KEY
from truthlens.api.main import create_app
from truthlens.bootstrap import build_deps
from truthlens.cnnrnn.artifact import save_tracenet
from truthlens.cnnrnn.model import TraceNet
from truthlens.config import Settings
from truthlens.errors import DecodeError, PayloadTooLarge, UploadRejected
from truthlens.ingest.validator import has_image_magic, validate_image_upload
from truthlens.modeling.store import ModelRegistry


def _manifest() -> dict[str, object]:
    return {
        "model_name": "TraceNet",
        "platt": [1.0, 0.0],
        "thresholds": {"low": 0.35, "high": 0.65},
        "metrics": {"nested_auc": {"point": 0.5, "ci95": [0.4, 0.6]}},
    }


def _tiny() -> TraceNet:
    torch.manual_seed(0)
    return TraceNet(width=4, trace_width=4, hidden=8).eval()


def _make_image_bytes(ext: str = ".png", size: tuple[int, int] = (240, 180)) -> bytes:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("ext", [".jpg", ".png", ".webp"])
def test_has_image_magic_accepts_real_headers(ext: str) -> None:
    data = _make_image_bytes(ext)
    assert has_image_magic(data[:16])


def test_has_image_magic_rejects_non_images() -> None:
    assert not has_image_magic(b"not an image at all")
    assert not has_image_magic(b"\x00\x00\x00\x18ftypisom")


def test_validate_image_upload_checks(cfg) -> None:
    png = _make_image_bytes(".png")
    assert validate_image_upload("photo.png", png[:16], len(png), cfg) == "photo.png"
    with pytest.raises(UploadRejected):
        validate_image_upload("photo.gif", png[:16], len(png), cfg)
    with pytest.raises(UploadRejected):
        validate_image_upload("photo.png", png[:16], 0, cfg)
    with pytest.raises(UploadRejected):
        validate_image_upload("photo.png", b"fake-bytes-here", 15, cfg)
    small = cfg.model_copy(
        update={"limits": cfg.limits.model_copy(update={"max_upload_mb": 1})}
    )
    with pytest.raises(PayloadTooLarge):
        validate_image_upload("photo.png", png[:16], 2 * 1024 * 1024, small)


def test_trace_service_analyzes_still_image(tmp_path: Path, cfg) -> None:
    settings = Settings(model_dir=tmp_path / "models", work_dir=tmp_path / "work")
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(_make_image_bytes(".png"))
    service = build_deps(settings, cfg, autostart=False).service()
    out = service.analyze_image(img_path)
    assert out["media_type"] == "image"
    assert 0.0 <= out["p_fake"] <= 1.0
    assert out["verdict"] in {"likely real", "uncertain", "likely AI"}
    assert len(out["justification"]["frames"]) == 1
    assert out["justification"]["frames"][0]["cam_thumb"]
    assert any(
        "still image" in w.lower()
        for w in out["justification"]["reliability"]["quality_warnings"]
    )


def test_api_analyze_accepts_valid_image_and_rejects_spoofed(
    tmp_path: Path, cfg
) -> None:
    settings = Settings(
        model_dir=tmp_path / "models",
        work_dir=tmp_path / "work",
        user_key=USER_KEY,
        admin_key="",
        auth_disabled=False,
    )
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    deps = build_deps(settings, cfg, autostart=False)
    client = TestClient(create_app(deps), raise_server_exceptions=False)
    headers = {"X-API-Key": USER_KEY}

    spoofed = client.post(
        "/v1/analyze",
        headers=headers,
        files={"file": ("spoof.png", b"plain text pretending to be png", "image/png")},
    )
    assert spoofed.status_code == 400

    png = _make_image_bytes(".png")
    ok = client.post(
        "/v1/analyze",
        headers=headers,
        files={"file": ("sample.png", png, "image/png")},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["media_type"] == "image"
    assert 0.0 <= body["p_fake"] <= 1.0
    assert "provenance" in body


def test_photos_are_decoded_in_the_worker_and_have_no_timeline(
    tmp_path: Path, cfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(model_dir=tmp_path / "models", work_dir=tmp_path / "work")
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    path = tmp_path / "sample.png"
    path.write_bytes(_make_image_bytes(".png"))
    service = build_deps(settings, cfg, autostart=False).service()

    def never(*_: object) -> None:
        raise AssertionError("the web process must not decode uploads")

    monkeypatch.setattr(cv2, "imread", never)
    out = service.analyze_image(path)["justification"]
    assert out["frame_scores"] == [] and out["sampling"] == {}
    assert not any("window" in line for line in out["reasoning"])


def test_a_picture_claiming_huge_dimensions_is_refused(tmp_path: Path, cfg) -> None:
    settings = Settings(model_dir=tmp_path / "models", work_dir=tmp_path / "work")
    save_tracenet(ModelRegistry(settings.model_dir), _tiny(), _manifest())
    path = tmp_path / "bomb.png"
    cv2.imwrite(str(path), np.zeros((7000, 7000), np.uint8))
    service = build_deps(settings, cfg, autostart=False).service()
    with pytest.raises(DecodeError):
        service.analyze_image(path)
