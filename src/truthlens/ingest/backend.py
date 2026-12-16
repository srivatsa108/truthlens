"""AnalysisBackend implementations. Decoding never happens in the API process."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

from truthlens.errors import DecodeError, TruthLensError, ValidationFailed


def _limits(cpu_s: int, mem_bytes: int) -> Any:
    def apply() -> None:  # runs in the child between fork and exec
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        if sys.platform == "linux":  # RLIMIT_AS is not enforced on macOS
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))

    return apply


class SubprocessBackend:
    """Runs `python -m truthlens.worker` with a timeout and resource limits."""

    def __init__(self, timeout_s: int, mem_mb: int = 4096) -> None:
        self._timeout = timeout_s
        self._mem = mem_mb * 1024 * 1024

    def analyze(self, path: Path, mode: str = "features") -> dict[str, Any]:
        argv = [sys.executable, "-m", "truthlens.worker", mode, str(path)]
        try:
            proc = subprocess.run(  # noqa: S603
                argv,
                capture_output=True,
                timeout=self._timeout,
                check=False,
                preexec_fn=_limits(self._timeout + 5, self._mem),  # noqa: PLW1509
            )
        except subprocess.TimeoutExpired as exc:
            raise DecodeError("Analysing the video took too long.") from exc
        try:
            payload: dict[str, Any] = json.loads(proc.stdout.decode() or "{}")
        except json.JSONDecodeError as exc:
            raise DecodeError("The video could not be processed.") from exc
        if "error" in payload:
            cls: type[TruthLensError] = (
                ValidationFailed
                if payload.get("code") == "invalid_input"
                else DecodeError
            )
            raise cls(str(payload["error"]))
        return payload


class WorkerContainerBackend:
    """Placeholder for the hardened profile (separate worker container)."""

    def analyze(self, path: Path, mode: str = "features") -> dict[str, Any]:
        raise NotImplementedError("Only available in the hardened profile.")
