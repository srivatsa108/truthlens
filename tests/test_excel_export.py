"""The Excel export: a valid zip of well-formed XML, no formulas, right values."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile

from truthlens.services.excel_export import build_workbook, results_workbook

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _rows(data: bytes, sheet: int = 1) -> list[list[str]]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml"))
    out = []
    for row in root.iterfind(".//m:row", NS):
        out.append(["".join(c.itertext()) for c in row.iterfind("m:c", NS)])
    return out


def test_every_part_is_well_formed_xml() -> None:
    data = build_workbook({"A": [["h"], [1]], "B": [["x", "y"], ["a", 2.5]]})
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.testzip() is None
        for n in z.namelist():
            ET.fromstring(z.read(n))


def test_values_round_trip_and_formulas_stay_text() -> None:
    data = build_workbook({"S": [["name", "v"], ["=1+1", 0.25], ["a&b<c>", True]]})
    rows = _rows(data)
    assert rows[1] == ["=1+1", "0.25"]
    assert rows[2][0] == "a&b<c>"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert b"<f>" not in z.read("xl/worksheets/sheet1.xml")


def test_illegal_characters_and_sheet_names_are_cleaned() -> None:
    data = build_workbook({"a/b:c?": [["h"], ["x\x00y"]], "a-b-c-": [["h"]]})
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        wb = z.read("xl/workbook.xml").decode()
    assert "a-b-c-" in wb and "a-b-c- 2" in wb
    assert _rows(data)[1] == ["xy"]


def test_nan_does_not_corrupt_the_file() -> None:
    data = build_workbook({"S": [["v"], [float("nan")]]})
    assert _rows(data)[1] == ["n/a"]


def test_results_workbook_has_three_sheets_and_verdicts() -> None:
    manifest = {
        "version": "v0001",
        "model_name": "rf",
        "metrics": {"nested_auc": {"point": 0.9, "ci95": [0.8, 0.95]}},
        "comparison": {"rf": {"auc_mean": 0.9, "auc_std": 0.02}},
        "thresholds": [0.3, 0.7],
    }
    batch = {
        "valid": True,
        "n": 3,
        "failed": [],
        "items": [
            {"name": "a.mp4", "p_fake": 0.1, "status": "ok"},
            {"name": "b.mp4", "p_fake": 0.5, "status": "ok"},
            {"name": "c.mp4", "p_fake": 0.9, "status": "ok"},
        ],
    }
    data = results_workbook(manifest, batch, 0.3, 0.7)
    preds = _rows(data, 3)
    assert preds[0] == ["filename", "p_fake", "verdict", "status"]
    assert [r[2] for r in preds[1:]] == ["likely real", "uncertain", "likely AI"]
    assert any(r[0] == "Model" and r[1] == "rf" for r in _rows(data, 1))


def test_results_workbook_without_a_model_still_opens() -> None:
    data = results_workbook(None, None, 0.3, 0.7)
    assert _rows(data, 1)[1] == ["Model", "No trained model yet"]


def test_results_workbook_adds_video_and_source_sheets() -> None:
    videos = [
        {"filename": "a.mp4", "label": "Real", "source": "s1", "p_fake": 0.1,
         "verdict": "likely real", "outcome": "correct"},
        {"filename": "b.mp4", "label": "Real", "source": "s1", "p_fake": 0.9,
         "verdict": "likely AI", "outcome": "wrong"},
        {"filename": "c.mp4", "label": "AI", "source": "s2", "p_fake": 0.5,
         "verdict": "uncertain", "outcome": "uncertain"},
    ]  # fmt: skip
    data = results_workbook(None, None, 0.3, 0.7, videos)
    rows = _rows(data, 4)
    assert rows[0][0] == "filename" and len(rows) == 4
    assert [r[5] for r in rows[1:]] == ["correct", "wrong", "uncertain"]
    by_source = _rows(data, 5)
    assert by_source[0][1] == "source" and len(by_source) == 3
    assert by_source[1][:3] == ["AI", "s2", "1"]
    assert by_source[2][:3] == ["Real", "s1", "2"]
