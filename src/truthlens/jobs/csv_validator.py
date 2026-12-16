"""CsvValidator: a plain function the Batch page and the tests both use."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter

HEADER = ["filename", "p_fake"]


def validate_predictions_csv(
    text: str, expected_names: list[str], expected_rows: int | None = None
) -> list[str]:
    """Return a list of problems; empty means the file is valid."""
    problems: list[str] = []
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows or rows[0] != HEADER:
        return [f"Header must be exactly {','.join(HEADER)}."]
    body = rows[1:]
    want = expected_rows if expected_rows is not None else len(expected_names)
    if len(body) != want:
        problems.append(f"Expected {want} rows but found {len(body)}.")
    names = [r[0] for r in body if r]
    dup = [n for n, c in Counter(names).items() if c > 1]
    if dup:
        problems.append(f"Duplicate file names: {len(dup)}.")
    missing = set(expected_names) - set(names)
    extra = set(names) - set(expected_names)
    if missing:
        problems.append(f"Missing file names: {len(missing)}.")
    if extra:
        problems.append(f"Unexpected file names: {len(extra)}.")
    for i, r in enumerate(body, start=2):
        if len(r) != 2:
            problems.append(f"Row {i} does not have exactly two columns.")
            continue
        try:
            v = float(r[1])
        except ValueError:
            problems.append(f"Row {i}: probability is not a number.")
            continue
        if not math.isfinite(v) or not 0.0 <= v <= 1.0:
            problems.append(f"Row {i}: probability {v} is outside [0, 1].")
    return problems
