"""What a file says about itself: Content Credentials (C2PA) and a few tags.

This is a second signal beside the model. Credentials are signed and hard to forge,
but most videos have none, and re-uploading usually strips them: their absence says
nothing. Tags are plain text anyone can edit.

The C2PA library is native code reading an untrusted file, so it runs in a child
process: `python -m truthlens.ingest.provenance <path>` prints JSON.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TAGS = ("encoder", "software", "comment", "creation_time", "make", "model")
_AI_SOURCES = ("trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia")
TIMEOUT_S = 20


def summarise(store: dict[str, Any]) -> dict[str, Any]:
    """The parts of a C2PA manifest store that matter here."""
    manifest = store.get("manifests", {}).get(store.get("active_manifest"), {})
    if not manifest:
        return {"credentials": None, "ai_declared": False}
    declared = any(
        str(a.get("digitalSourceType", "")).lower().endswith(_AI_SOURCES)
        for m in store.get("manifests", {}).values()
        for x in m.get("assertions", [])
        if str(x.get("label", "")).startswith("c2pa.actions")
        for a in x.get("data", {}).get("actions", [])
    )
    info = manifest.get("claim_generator_info") or [{}]
    made = info[0].get("name") or manifest.get("claim_generator") or "unknown"
    return {
        "credentials": {
            "made_with": str(made)[:80],
            "signed_by": str(
                manifest.get("signature_info", {}).get("issuer", "unknown")
            )[:80],
            "state": str(store.get("validation_state", "unknown"))[:20],
        },
        "ai_declared": declared,
    }


def _read_credentials(path: Path) -> dict[str, Any]:
    import c2pa

    with path.open("rb") as f:
        head = f.read(12)
        f.seek(0)
        if head[4:8] != b"ftyp":  # C2PA covers MP4 and MOV, not WebM
            return {"credentials": None, "ai_declared": False}
        mime = "video/quicktime" if head[8:12] == b"qt  " else "video/mp4"
        try:
            reader = c2pa.Reader(mime, f)
        except c2pa.C2paError:  # no manifest, or one that cannot be parsed
            return {"credentials": None, "ai_declared": False}
        with reader:
            return summarise(json.loads(reader.json()))


def _read_tags(path: Path) -> dict[str, str]:
    argv = ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
            "-show_entries", "format_tags", "-of", "json", str(path)]  # fmt: skip
    out = subprocess.run(argv, capture_output=True, timeout=10, check=False)
    tags = json.loads(out.stdout or b"{}").get("format", {}).get("tags", {})
    return {k: str(v)[:120] for k, v in tags.items() if k.lower() in TAGS}


def inspect(path: Path) -> dict[str, Any]:
    """Never raises: a file that cannot be inspected just has nothing to report."""
    empty: dict[str, Any] = {"credentials": None, "ai_declared": False, "tags": {}}
    try:
        out = subprocess.run(
            [sys.executable, "-m", "truthlens.ingest.provenance", str(path)],
            capture_output=True, timeout=TIMEOUT_S, check=True,
        )  # fmt: skip
        return {**empty, **json.loads(out.stdout)}
    except (subprocess.SubprocessError, OSError, ValueError):
        return empty


if __name__ == "__main__":
    target = Path(sys.argv[1])
    print(json.dumps({**_read_credentials(target), "tags": _read_tags(target)}))
