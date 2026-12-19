"""Minimal .xlsx writer using only the standard library (no new dependency).

Writes plain tables: text and numbers, a bold header row and sensible column widths.
Cells are stored as inline strings, so no value is ever interpreted as a formula.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Sequence
from typing import Any
from xml.sax.saxutils import escape

Cell = str | int | float | bool | None
_BAD_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_BAD_SHEET = re.compile(r"[\[\]:*?/\\]")


def _col(i: int) -> str:
    name = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        name = chr(65 + r) + name
    return name


def _text(value: str) -> str:
    return escape(_BAD_XML.sub("", value))


def _sheet_name(name: str, used: set[str]) -> str:
    base = _BAD_SHEET.sub("-", name).strip("'") or "Sheet"
    base = base[:31]
    out, n = base, 2
    while out.lower() in used:
        suffix = f" {n}"
        out, n = base[: 31 - len(suffix)] + suffix, n + 1
    used.add(out.lower())
    return out


def _cell(ref: str, value: Cell, style: int) -> str:
    s = f' s="{style}"' if style else ""
    if value is None:
        return ""
    if isinstance(value, bool):
        return f'<c r="{ref}"{s} t="b"><v>{int(value)}</v></c>'
    if isinstance(value, int | float):
        if value != value or value in (float("inf"), float("-inf")):
            return f'<c r="{ref}"{s} t="inlineStr"><is><t>n/a</t></is></c>'
        return f'<c r="{ref}"{s}><v>{value!r}</v></c>'
    return (
        f'<c r="{ref}"{s} t="inlineStr"><is>'
        f'<t xml:space="preserve">{_text(str(value))}</t></is></c>'
    )


def _sheet_xml(rows: Sequence[Sequence[Cell]]) -> str:
    widths: list[int] = []
    for row in rows:
        for i, v in enumerate(row):
            n = len(str(v)) if v is not None else 0
            if i >= len(widths):
                widths.append(n)
            else:
                widths[i] = max(widths[i], n)
    cols = "".join(
        f'<col min="{i + 1}" max="{i + 1}" width="{min(max(w + 2, 8), 70)}" customWidth="1"/>'
        for i, w in enumerate(widths)
    )
    body = []
    for r, row in enumerate(rows, start=1):
        cells = "".join(
            _cell(f"{_col(c)}{r}", v, 1 if r == 1 else 0) for c, v in enumerate(row)
        )
        body.append(f'<row r="{r}">{cells}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
        'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        f"<cols>{cols}</cols><sheetData>{''.join(body)}</sheetData></worksheet>"
    )


_STYLES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
    '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
    '<fills count="2"><fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill></fills>'
    '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
)


def build_workbook(sheets: dict[str, Sequence[Sequence[Cell]]]) -> bytes:
    """Return the bytes of an .xlsx file. Each sheet is a list of rows; row 1 is the header."""
    if not sheets:
        raise ValueError("A workbook needs at least one sheet.")
    used: set[str] = set()
    names = [_sheet_name(n, used) for n in sheets]
    n = len(names)
    ns = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
    ct = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + "".join(
            f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(n)
        )
        + "</Types>"
    )
    root_rels = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships {ns}>'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
        + "".join(
            f'<sheet name="{_text(nm)}" sheetId="{i + 1}" r:id="rId{i + 1}"/>'
            for i, nm in enumerate(names)
        )
        + "</sheets></workbook>"
    )
    wb_rels = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships {ns}>'
        + "".join(
            f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
            for i in range(n)
        )
        + f'<Relationship Id="rId{n + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        z.writestr("xl/styles.xml", _STYLES)
        for i, rows in enumerate(sheets.values()):
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", _sheet_xml(rows))
    return buf.getvalue()


def results_workbook(
    manifest: dict[str, Any] | None,
    batch: dict[str, Any] | None,
    low: float,
    high: float,
    videos: list[dict[str, Any]] | None = None,
) -> bytes:
    """Summary, model comparison and predictions, from the saved manifest and batch report.

    With `videos` (label, source, out-of-fold score per labelled video) it also adds the
    "All videos" and "By source" sheets.
    """
    summary: list[list[Cell]] = [["Item", "Value"]]
    comparison: list[list[Cell]] = [
        [
            "Candidate",
            "Grouped-CV AUC (mean)",
            "Grouped-CV AUC (std)",
            "Nested AUC (mean)",
        ]
    ]
    if manifest:
        m = manifest.get("metrics", {})
        auc = m.get("nested_auc", {})
        pr = m.get("nested_pr_auc", {})
        ci = auc.get("ci95") or [None, None]
        pci = pr.get("ci95") or [None, None]
        summary += [
            ["Model version", manifest.get("version")],
            ["Model", manifest.get("model_name")],
            ["Created", manifest.get("created")],
            ["Training videos", manifest.get("n_videos")],
            ["Source groups", manifest.get("n_groups")],
            ["Nested grouped-CV ROC-AUC", auc.get("point")],
            ["ROC-AUC 95% CI low", ci[0]],
            ["ROC-AUC 95% CI high", ci[1]],
            ["PR-AUC", pr.get("point")],
            ["PR-AUC 95% CI low", pci[0]],
            ["PR-AUC 95% CI high", pci[1]],
            ["Brier score", m.get("brier")],
            ["Log-loss", m.get("log_loss")],
            ["Share uncertain", m.get("share_uncertain")],
            ["Likely real below", low],
            ["Likely AI above", high],
            ["Why this model", manifest.get("selection_reason")],
        ]
        nested = manifest.get("nested") or {}
        for name, v in (manifest.get("comparison") or {}).items():
            comparison.append(
                [
                    name,
                    v.get("auc_mean"),
                    v.get("auc_std"),
                    (nested.get(name) or {}).get("auc_mean"),
                ]
            )
    else:
        summary.append(["Model", "No trained model yet"])
    predictions: list[list[Cell]] = [["filename", "p_fake", "verdict", "status"]]
    if batch:
        summary += [
            ["Predictions file valid", batch.get("valid")],
            ["Videos scored", batch.get("n")],
            ["Videos that failed", len(batch.get("failed", []))],
        ]
        for it in batch.get("items", []):
            p = float(it["p_fake"])
            verdict = (
                "likely real" if p < low else "likely AI" if p > high else "uncertain"
            )
            predictions.append([it["name"], round(p, 6), verdict, it["status"]])
    sheets: dict[str, Sequence[Sequence[Cell]]] = {
        "Summary": summary,
        "Model comparison": comparison,
        "Predictions": predictions,
    }
    if videos:
        sheets["All videos"] = _video_rows(videos)
        sheets["By source"] = _source_rows(videos)
    return build_workbook(sheets)


def _video_rows(videos: list[dict[str, Any]]) -> list[list[Cell]]:
    rows: list[list[Cell]] = [
        [
            "filename",
            "true label",
            "source",
            "AI score (out-of-fold)",
            "verdict",
            "outcome",
        ]
    ]
    for v in videos:
        rows.append(
            [
                v["filename"],
                v["label"],
                v["source"],
                round(float(v["p_fake"]), 4),
                v["verdict"],
                v["outcome"],
            ]
        )
    return rows


def _source_rows(videos: list[dict[str, Any]]) -> list[list[Cell]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for v in videos:
        groups.setdefault((v["label"], v["source"]), []).append(v)
    rows: list[list[Cell]] = [
        [
            "true label",
            "source",
            "videos",
            "mean AI score",
            "share correct",
            "wrong",
            "uncertain",
        ]
    ]
    for (label, source), vs in sorted(groups.items()):
        n = len(vs)
        rows.append(
            [
                label,
                source,
                n,
                round(sum(float(v["p_fake"]) for v in vs) / n, 3),
                round(sum(v["outcome"] == "correct" for v in vs) / n, 3),
                sum(v["outcome"] == "wrong" for v in vs),
                sum(v["outcome"] == "uncertain" for v in vs),
            ]
        )
    return rows
