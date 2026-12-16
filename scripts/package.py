"""Build <Team>.zip from tracked source and verify nothing private is inside."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".env", ".pem", ".key"}
FORBIDDEN_NAMES = {".env", "id_rsa", "credentials.json"}
SECRET_PATTERNS = [
    re.compile(
        r"(?i)(api[_-]?key|secret|password|token)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{20,}"
    ),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
EXTRA = ["predictions.csv", "docs", "screenshots", "README.txt", "reports/sbom.json"]
MODEL_NOTE = (
    "The trained model is not bundled by default. Rebuild it from the supplied training "
    "data with the Train page, or copy models/ from the team machine next to this folder.\n"
)


def tracked_files() -> list[Path]:
    out = subprocess.run(  # noqa: S603
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,  # noqa: S607
    ).stdout.splitlines()
    return [ROOT / p for p in out]


def candidate_files(include_model: bool) -> list[Path]:
    files = {p for p in tracked_files() if p.is_file()}
    for name in EXTRA:
        path = ROOT / name
        if path.is_file():
            files.add(path)
        elif path.is_dir():
            files |= {p for p in path.rglob("*") if p.is_file()}
    if include_model:
        files |= {p for p in (ROOT / "models").rglob("*") if p.is_file()}
    return sorted(files)


def problems(files: list[Path]) -> list[str]:
    bad: list[str] = []
    for f in files:
        rel = f.relative_to(ROOT)
        if f.suffix.lower() in FORBIDDEN_SUFFIXES or f.name in FORBIDDEN_NAMES:
            bad.append(f"forbidden file: {rel}")
            continue
        if f.suffix in {
            ".py",
            ".md",
            ".txt",
            ".toml",
            ".yml",
            ".yaml",
            ".json",
            ".cfg",
            ".example",
        }:
            text = f.read_text(errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(text) and f.name not in {"package.py", ".env.example"}:
                    bad.append(f"possible secret in: {rel}")
                    break
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="TeamName")
    ap.add_argument("--include-model", action="store_true")
    ap.add_argument("--allow-placeholders", action="store_true", help="dry run only")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", args.team):
        print("Team name may only contain letters, digits, - and _")
        return 2
    if not (ROOT / "README.txt").exists():
        print("README.txt is required by the brief.")
        return 2
    left = (ROOT / "README.txt").read_text().count("[[")
    if left and not args.allow_placeholders:
        print(f"README.txt still has {left} [[placeholder]] value(s). Fill them first.")
        return 1
    files = candidate_files(args.include_model)
    bad = problems(files)
    if bad:
        print("Refusing to package:\n  " + "\n  ".join(bad))
        return 1
    out = ROOT.parent / f"{args.team}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, Path(args.team) / f.relative_to(ROOT))
        if not args.include_model:
            zf.writestr(str(Path(args.team) / "models" / "README.txt"), MODEL_NOTE)
    # verify the archive itself, not just the input list
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
    leaked = [
        n
        for n in names
        if Path(n).suffix.lower() in FORBIDDEN_SUFFIXES
        or Path(n).name in FORBIDDEN_NAMES
    ]
    if leaked:
        out.unlink()
        print("Archive contained forbidden files; deleted:", leaked[:5])
        return 1
    print(f"Wrote {out} ({len(names)} files, no videos, .env or secrets found).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
