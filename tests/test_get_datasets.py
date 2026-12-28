from __future__ import annotations

from pathlib import Path

from scripts.get_datasets import genvideo_target, target_for


def test_archive_members_land_by_label_and_source() -> None:
    assert target_for("train/fake/cogvideox/a.mp4") == Path(
        "genbuster-train/ai/cogvideox/a.mp4"
    )
    assert target_for("train/real/b.mp4") == Path("genbuster-train/real/real/b.mp4")
    assert target_for("GenBuster-Bench/ood/fake/sora/c.mp4") == Path(
        "genbuster-bench/ood/ai/sora/c.mp4"
    )
    assert target_for("GenBuster-Bench/id/real/d.mp4") == Path(
        "genbuster-bench/id/real/real/d.mp4"
    )


def test_archive_members_cannot_escape() -> None:
    assert target_for("train/fake/../../x.mp4") is None
    assert target_for("/train/fake/x.mp4") is None
    assert target_for("train/fake/readme.txt") is None


def test_genvideo_clips_are_filed_by_label_and_generator() -> None:
    fake = {"label": "fake", "generator": "Zero/Scope"}
    assert genvideo_target("a/1.mp4", fake) == Path("genvideo/ai/zeroscope/1.mp4")
    real = {"label": "real", "generator": "real"}
    assert genvideo_target("../2.mp4", real) == Path("genvideo/real/genvideo/2.mp4")
    assert genvideo_target("3.json", real) is None
    assert genvideo_target("4.mp4", {"label": "?", "generator": "x"}) is None
