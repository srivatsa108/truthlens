"""One command, many gates. Each gate is a small class behind a Protocol.

Usage: python scripts/verify.py [--fast] [--only G1,G2] [--fail-fast]
Writes reports/verify_<timestamp>.json and reports/latest.md.
Exit code is non-zero if any gate FAILs. A gate whose tool is missing is reported as
SKIP ("not verified") and is never counted as a pass.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PY = (
    str(ROOT / ".venv/bin/python")
    if (ROOT / ".venv/bin/python").exists()
    else sys.executable
)
BIN = Path(PY).parent
CFG = tomllib.loads((ROOT / "config/verify.toml").read_text())
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}


@dataclass
class Result:
    gate: str
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str
    seconds: float = 0.0


class Gate(Protocol):
    id: str
    name: str

    def run(self) -> Result: ...


def sh(argv: list[str], log: str, env: dict[str, str] | None = None) -> tuple[int, str]:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "logs").mkdir(exist_ok=True)
    p = subprocess.run(
        argv, cwd=ROOT, env=env or ENV, capture_output=True, text=True, check=False
    )  # noqa: S603
    out = (p.stdout or "") + (p.stderr or "")
    (REPORTS / "logs" / f"{log}.log").write_text(out)
    return p.returncode, out


def tool(name: str) -> str | None:
    local = BIN / name
    return str(local) if local.exists() else shutil.which(name)


def result(g: Gate, ok: bool, detail: str) -> Result:
    return Result(g.id, g.name, "PASS" if ok else "FAIL", detail)


def skip(g: Gate, why: str) -> Result:
    return Result(g.id, g.name, "SKIP", f"NOT VERIFIED: {why}")


class G1:
    id, name = "G1", "Style and types"

    def run(self) -> Result:
        steps = [
            (
                "ruff check",
                [str(BIN / "ruff"), "check", "src", "ui", "tests", "scripts"],
            ),
            (
                "ruff format",
                [
                    str(BIN / "ruff"),
                    "format",
                    "--check",
                    "src",
                    "ui",
                    "tests",
                    "scripts",
                ],
            ),
            ("mypy --strict", [str(BIN / "mypy"), "src/truthlens"]),
        ]
        bad = [n for n, a in steps if sh(a, f"g1_{n.split()[0]}")[0] != 0]
        return result(
            self, not bad, "zero errors" if not bad else f"failed: {', '.join(bad)}"
        )


class G2:
    id, name = "G2", "Tests and coverage"

    def run(self) -> Result:
        cov = REPORTS / "coverage.json"
        code, out = sh(
            [
                PY,
                "-m",
                "pytest",
                "tests",
                "-q",
                "-p",
                "no:warnings",
                "--cov=truthlens",
                f"--cov-report=json:{cov}",
            ],
            "g2_pytest",
        )
        pct = (
            json.loads(cov.read_text())["totals"]["percent_covered"]
            if cov.exists()
            else 0.0
        )
        floor = CFG["coverage"]["min_percent"]
        m = re.search(r"(\d+) passed", out)
        return result(
            self,
            code == 0 and pct >= floor,
            f"{m.group(1) if m else '?'} passed, coverage {pct:.1f}% (floor {floor}%)",
        )


class G3:
    id, name = "G3", "Security static checks"

    def run(self) -> Result:
        notes: list[str] = []
        ok = True
        level = "-lll" if CFG["security"]["bandit_min_severity"] == "high" else "-ll"
        code, _ = sh([str(BIN / "bandit"), "-q", "-r", "src", "ui", level], "g3_bandit")
        ok &= code == 0
        notes.append(f"bandit {'ok' if code == 0 else 'FINDINGS'}")
        code, _ = sh(
            [str(BIN / "pip-audit"), "-r", "requirements.txt", "--disable-pip"],
            "g3_pipaudit",
        )
        ok &= code == 0
        notes.append(f"pip-audit {'ok' if code == 0 else 'VULNERABLE'}")
        for t in ("gitleaks", "semgrep"):
            if tool(t):
                argv = (
                    [t, "detect", "--no-banner"]
                    if t == "gitleaks"
                    else [t, "--config", "auto", "--error", "src"]
                )
                code, _ = sh(argv, f"g3_{t}")
                ok &= code == 0
                notes.append(f"{t} {'ok' if code == 0 else 'FINDINGS'}")
            else:
                notes.append(f"{t} NOT RUN (not installed)")
        return result(self, ok, "; ".join(notes))


class G4:
    id, name = "G4", "Container and compose assertions"

    def run(self) -> Result:
        if not shutil.which("docker"):
            return skip(self, "docker CLI not installed")
        env = {**ENV, "TRUTHLENS_USER_KEY": "u" * 40, "TRUTHLENS_ADMIN_KEY": "a" * 40}
        code, out = sh(
            ["docker", "compose", "config", "--format", "json"], "g4_compose", env
        )
        if code != 0:
            return result(self, False, "docker compose config failed")
        cfg = json.loads(out)
        bad: list[str] = []
        for name, svc in cfg["services"].items():
            if not svc.get("read_only"):
                bad.append(f"{name}: not read_only")
            if "ALL" not in (svc.get("cap_drop") or []):
                bad.append(f"{name}: cap_drop ALL missing")
            if "no-new-privileges:true" not in (svc.get("security_opt") or []):
                bad.append(f"{name}: no-new-privileges missing")
            if not svc.get("mem_limit") or not svc.get("cpus"):
                bad.append(f"{name}: limits missing")
            if str(svc.get("user", "")).split(":")[0] in {"", "0", "root"}:
                bad.append(f"{name}: runs as root")
            for port in svc.get("ports") or []:
                if name != "ui" or port.get("host_ip") != "127.0.0.1":
                    bad.append(
                        f"{name}: publishes {port.get('published')} beyond 127.0.0.1 or from a non-UI service"
                    )
        if "internal" not in cfg.get("networks", {}) or not cfg["networks"][
            "internal"
        ].get("internal"):
            bad.append("internal network is not internal")
        note = "; trivy NOT RUN (not installed)" if not tool("trivy") else ""
        return result(
            self,
            not bad,
            ("compose assertions hold" if not bad else "; ".join(bad)) + note,
        )


class Pytest:
    """Run a subset of the tests."""

    def __init__(self, gid: str, name: str, args: list[str]) -> None:
        self.id, self.name, self._args = gid, name, args

    def run(self) -> Result:
        code, out = sh(
            [
                PY,
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "-q",
                "-p",
                "no:warnings",
                *self._args,
            ],
            f"{self.id.lower()}_pytest",
        )
        m = re.search(r"(\d+) passed", out)
        return result(
            self,
            code == 0,
            f"{m.group(1) if m else 0} passed" if code == 0 else "see reports/logs",
        )


class G11:
    id, name = "G11", "Packaging dry run"

    def run(self) -> Result:
        code, out = sh(
            [
                PY,
                "scripts/package.py",
                "--team",
                "VerifyDryRun",
                "--allow-placeholders",
            ],
            "g11_package",
        )
        (ROOT.parent / "VerifyDryRun.zip").unlink(missing_ok=True)
        return result(
            self,
            code == 0,
            out.strip().splitlines()[-1][:110] if out.strip() else "no output",
        )


class G15:
    id, name = "G15", "Documentation (needs trained results)"

    def run(self) -> Result:
        code, out = sh([PY, "scripts/docs_check.py"], "g15_docs")
        first = out.strip().splitlines()
        return result(
            self,
            code == 0,
            "docs-check passed"
            if code == 0
            else f"{len(first) - 1} issue(s): "
            + (first[1].strip() if len(first) > 1 else ""),
        )


def all_gates() -> dict[str, Gate]:
    gates: list[Gate] = [
        G1(), G2(), G3(), G4(),
        Pytest("G5", "Security tests", ["tests/test_api_security.py"]),
        Pytest("G10", "Reproducibility", ["tests/test_stress_and_honesty.py", "-k", "same_seed or metamorphic"]),
        G11(),
        Pytest("G12", "Logic correctness (known-answer, metamorphic)", ["tests/test_features.py", "tests/test_modeling.py"]),
        Pytest("G8", "Stress and abuse", ["tests/test_stress_and_honesty.py", "-k", "flood or abuse or timeout or throttled"]),
        G15(),
    ]  # fmt: skip
    return {g.id: g for g in gates}


FAST = ["G1", "G2", "G3", "G5"]
FULL = ["G1", "G2", "G3", "G4", "G5", "G8", "G10", "G11", "G12"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument(
        "--with-docs", action="store_true", help="include G15 (needs real results)"
    )
    args = ap.parse_args()
    gates = all_gates()
    ids = (
        args.only.split(",")
        if args.only
        else FAST
        if args.fast
        else FULL + (["G15"] if args.with_docs else [])
    )
    results: list[Result] = []
    for gid in ids:
        t0 = time.time()
        r = gates[gid].run()
        r.seconds = round(time.time() - t0, 1)
        results.append(r)
        print(
            f"{r.status:5} {r.gate:4} {r.name:48} {r.detail}  ({r.seconds}s)",
            flush=True,
        )
        if args.fail_fast and r.status == "FAIL":
            break
    REPORTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (REPORTS / f"verify_{stamp}.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2)
    )
    lines = [
        "# Verification report",
        "",
        f"Run: {stamp}",
        "",
        "| Gate | Name | Status | Detail |",
        "|---|---|---|---|",
    ]
    lines += [f"| {r.gate} | {r.name} | {r.status} | {r.detail} |" for r in results]
    skipped = [r.gate for r in results if r.status == "SKIP"]
    if skipped:
        lines += ["", f"Not verified (tool missing): {', '.join(skipped)}."]
    (REPORTS / "latest.md").write_text("\n".join(lines) + "\n")
    failed = [r.gate for r in results if r.status == "FAIL"]
    print(
        "\nFAILED: " + ", ".join(failed) if failed else "\nAll executed gates passed."
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
