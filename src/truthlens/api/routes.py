"""HTTP routes. Deny by default: every route except /health needs a key."""

from __future__ import annotations

import base64
import contextlib
import json
import re
import tempfile
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import PlainTextResponse, Response
from slowapi import Limiter

from truthlens.api.schemas import (
    FreezeRequest,
    JobRequest,
    PromoteRequest,
    UrlRequest,
)
from truthlens.api.security import AuthGuard, Role, require_role
from truthlens.bootstrap import Deps
from truthlens.config import effective_config
from truthlens.errors import (
    Conflict,
    Forbidden,
    NotFound,
    PayloadTooLarge,
    TooManyRequests,
    UploadRejected,
)
from truthlens.ingest.fetch_url import fetch
from truthlens.ingest.provenance import inspect
from truthlens.ingest.social import fetch_site, is_site_link
from truthlens.ingest.validator import (
    IMAGE_EXTENSIONS,
    extension_of,
    has_video_magic,
    is_image_ext,
    safe_display_name,
    validate_image_upload,
    validate_upload,
)
from truthlens.modeling.labels import list_videos
from truthlens.services.excel_export import results_workbook
from truthlens.services.feedback import record
from truthlens.services.verify import quick_verify

JOB_ID = re.compile(r"^[0-9a-f]{32}$")
REPORT_FILES = {
    "evaluation": "EVALUATION.md",
    "model_selection": "MODEL_SELECTION.md",
    "model_card": "MODEL_CARD.md",
    "failure_gallery": "FAILURE_GALLERY.md",
    "feature_hypotheses": "FEATURE_HYPOTHESES.md",
}
UNFREEZE_PHRASE = "UNFREEZE MODEL"
MAX_PARALLEL = 2  # analyses running at the same time


def build_router(deps: Deps, guard: AuthGuard, limiter: Limiter) -> APIRouter:
    r = APIRouter()
    cfg = deps.cfg
    slots = threading.BoundedSemaphore(MAX_PARALLEL)

    @contextlib.contextmanager
    def busy() -> Iterator[None]:
        if not slots.acquire(timeout=20):
            raise TooManyRequests("The server is busy. Try again in a moment.")
        try:
            yield
        finally:
            slots.release()

    def need(request: Request, minimum: Role) -> Role:
        return require_role(guard, request, minimum)

    @r.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @r.get("/v1/me")
    def me(request: Request) -> dict[str, Any]:
        return {
            "role": need(request, "user"),
            "frozen": deps.frozen(),
            # Lets the page turn down an oversized file before sending it.
            "max_upload_mb": cfg.limits.max_upload_mb,
            "max_duration_s": cfg.limits.max_duration_s,
        }

    # ---- detect -------------------------------------------------------
    def save_upload(request: Request, file: UploadFile) -> Path:
        """Copy an upload to a temporary file after checking size, type and content."""
        length = request.headers.get("content-length")
        cap = cfg.limits.max_upload_mb * 1024 * 1024
        if length and length.isdigit() and int(length) > cap + 1024 * 1024:
            raise PayloadTooLarge("The file is larger than the allowed upload size.")
        name = safe_display_name(file.filename or "", cfg.limits.max_filename_len)
        ext = extension_of(name)
        allowed = set(cfg.ingest.extensions) | IMAGE_EXTENSIONS
        if ext not in allowed:
            raise UploadRejected("Unsupported file type.")
        tmp = Path(tempfile.gettempdir()) / f"tl_{uuid.uuid4().hex}.{ext}"
        try:
            size, head = 0, b""
            with tmp.open("wb") as out:
                while chunk := file.file.read(1024 * 1024):
                    if not head:
                        head = chunk[:16]
                    size += len(chunk)
                    if size > cap:
                        raise PayloadTooLarge(
                            "The file is larger than the allowed upload size."
                        )
                    out.write(chunk)
            if is_image_ext(name):
                validate_image_upload(name, head, size, cfg)
            else:
                validate_upload(name, head, size, cfg)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return tmp

    def answer_for(path: Path, stability: bool) -> dict[str, Any]:
        with busy():
            svc = deps.service()
            result: dict[str, Any]
            if is_image_ext(path.name):
                if not hasattr(svc, "analyze_image"):
                    raise UploadRejected(
                        "Image analysis is not supported by this model."
                    )
                result = svc.analyze_image(path, with_stability=stability)
            else:
                result = svc.analyze(path, with_stability=stability)
            result["provenance"] = inspect(path)
        return result

    @r.post("/v1/analyze")
    @limiter.limit("30/minute")  # type: ignore[untyped-decorator]
    def analyze(
        request: Request, file: Annotated[UploadFile, File()], stability: bool = False
    ) -> dict[str, Any]:  # noqa: B008
        need(request, "user")
        tmp = save_upload(request, file)
        try:
            return answer_for(tmp, stability)
        finally:
            tmp.unlink(missing_ok=True)

    @r.post("/v1/analyze-url")
    @limiter.limit("10/minute")  # type: ignore[untyped-decorator]
    def analyze_url(request: Request, body: UrlRequest) -> dict[str, Any]:
        need(request, "user")
        tmp = Path(tempfile.gettempdir()) / f"tl_{uuid.uuid4().hex}.mp4"
        cap = cfg.limits.max_upload_mb * 1024 * 1024
        try:
            with busy():
                if is_site_link(body.url):
                    fetch_site(body.url, tmp, cap, int(cfg.limits.max_duration_s))
                else:
                    fetch(body.url, tmp, cap)
            return answer_for(tmp, body.stability)
        finally:
            tmp.unlink(missing_ok=True)

    @r.post("/v1/feedback")
    @limiter.limit("10/minute")  # type: ignore[untyped-decorator]
    def feedback(
        request: Request,
        answer: Annotated[Literal["real", "ai", "unsure"], Form()],
        verdict: Annotated[Literal["likely real", "uncertain", "likely AI"], Form()],
        p_fake: Annotated[float, Form(ge=0.0, le=1.0)],
        model: Annotated[str, Form(pattern=r"^[A-Za-z0-9._-]{1,32}$")],
        consent: Annotated[bool, Form()] = False,
        file: Annotated[UploadFile | None, File()] = None,
    ) -> dict[str, Any]:
        need(request, "user")
        tmp = save_upload(request, file) if consent and file is not None else None
        try:
            kept = record(deps.work_dir, answer, verdict, p_fake, model, tmp)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return {"saved": True, "video_kept": kept}

    # ---- folders and jobs (admin) ---------------------------------------
    @r.get("/v1/folders")
    def folders(request: Request) -> list[dict[str, Any]]:
        need(request, "admin")
        out = []
        for name, root in deps.folders().items():
            if name == "data":
                n = sum(
                    len(list_videos(root / sub, cfg.ingest.extensions))
                    for sub in ("original_videos", "fake_reels")
                )
            elif name == "sample":
                n = (
                    sum(
                        len(list_videos(p, cfg.ingest.extensions))
                        for p in root.iterdir()
                        if p.is_dir()
                    )
                    if root.is_dir()
                    else 0
                )
            else:
                n = len(list_videos(root, cfg.ingest.extensions))
            out.append({"name": name, "exists": root.is_dir(), "n_videos": n})
        return out

    @r.post("/v1/jobs/{job_type}", status_code=202)
    def start_job(
        request: Request, job_type: str, body: JobRequest | None = None
    ) -> dict[str, str]:
        need(request, "admin")
        if job_type == "train" and deps.frozen():
            raise Conflict("The model is frozen; training is disabled.")
        params = (body or JobRequest()).params.model_dump(exclude_none=True)
        return {"job_id": deps.runner.submit(job_type, params)}

    @r.get("/v1/jobs/{job_id}")
    def job_status(request: Request, job_id: str) -> dict[str, Any]:
        need(request, "admin")
        job = deps.jobs.get(job_id) if JOB_ID.match(job_id) else None
        if job is None:
            raise NotFound("Unknown job.")
        return job

    @r.delete("/v1/jobs/{job_id}")
    def cancel_job(request: Request, job_id: str) -> dict[str, str]:
        need(request, "admin")
        if not JOB_ID.match(job_id):
            raise NotFound("Unknown job.")
        deps.runner.cancel(job_id)
        return {"status": "cancel requested"}

    @r.get("/v1/job-latest/{job_type}")
    def latest(request: Request, job_type: str) -> dict[str, Any]:
        need(request, "admin")
        job = deps.jobs.latest(job_type) if job_type in deps.runner.types() else None
        if job is None:
            raise NotFound("No finished job of that type yet.")
        return job

    # ---- reports and model info -----------------------------------------
    @r.get("/v1/reports/{kind}")
    def report(request: Request, kind: str) -> dict[str, Any]:
        need(request, "user")
        if kind not in REPORT_FILES:
            raise NotFound("Unknown report.")
        path = deps.docs_dir / REPORT_FILES[kind]
        text = (
            path.read_text(encoding="utf-8") if path.exists() else "Not generated yet."
        )
        figs: dict[str, str] = {}
        fig_dir = deps.docs_dir / "figures"
        if fig_dir.is_dir():
            for p in sorted(fig_dir.glob("*.png"))[:12]:
                figs[p.name] = base64.b64encode(p.read_bytes()).decode()
        return {"markdown": text, "figures": figs}

    @r.get("/v1/accuracy")
    def accuracy(request: Request) -> dict[str, Any]:
        """Scores of the trained network on the sets held out from training."""
        need(request, "user")
        path = deps.docs_dir.parent / "reports" / "tracenet.json"
        if not path.exists():
            raise NotFound("No accuracy report yet.")
        report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return report

    @r.get("/v1/model-summary")
    def model_summary(request: Request) -> dict[str, Any]:
        need(request, "user")
        cur = deps.registry.current()
        if not cur:
            return {"available": False}
        m = deps.registry.manifest(cur)
        keep = (
            "version",
            "model_name",
            "metrics",
            "comparison",
            "nested",
            "thresholds",
            "selection_reason",
            "n_videos",
            "n_groups",
            "created",
        )
        return {"available": True, **{k: m.get(k) for k in keep}}

    @r.get("/v1/models")
    def models(request: Request) -> dict[str, Any]:
        need(request, "admin")
        versions = []
        for v in deps.registry.versions():
            m = deps.registry.manifest(v)
            versions.append(
                {
                    "version": v,
                    "model_name": m["model_name"],
                    "created": m["created"],
                    "metrics": m["metrics"],
                    "thresholds": m["thresholds"],
                }
            )
        return {
            "current": deps.registry.current(),
            "versions": versions,
            "audit": deps.registry.audit_log()[-50:],
        }

    @r.post("/v1/models/verify")
    def verify(request: Request, body: PromoteRequest) -> dict[str, Any]:
        need(request, "admin")
        return {"checks": quick_verify(deps.registry, body.version, cfg)}

    @r.post("/v1/models/promote")
    def promote(request: Request, body: PromoteRequest) -> dict[str, Any]:
        need(request, "admin")
        checks = quick_verify(deps.registry, body.version, cfg)
        if not all(c["ok"] for c in checks):
            raise Conflict("Quick-verify failed; the version was not promoted.")
        deps.registry.set_current(body.version, "quick-verify passed")
        return {"current": body.version, "checks": checks}

    @r.post("/v1/models/rollback")
    def rollback(request: Request) -> dict[str, str]:
        need(request, "admin")
        return {"current": deps.registry.rollback()}

    @r.post("/v1/freeze")
    def freeze(request: Request, body: FreezeRequest) -> dict[str, bool]:
        need(request, "admin")
        if not body.frozen and body.phrase != UNFREEZE_PHRASE:
            raise Forbidden("Type the confirmation phrase to unfreeze.")
        deps.set_frozen(body.frozen)
        deps.registry._log(
            "freeze" if body.frozen else "unfreeze", deps.registry.current() or "-"
        )  # noqa: SLF001
        return {"frozen": body.frozen}

    @r.get("/v1/config")
    def config(request: Request) -> dict[str, Any]:
        need(request, "admin")
        return {**effective_config(cfg), "frozen": deps.frozen()}

    @r.get("/v1/batch/csv")
    def batch_csv(request: Request) -> Response:
        need(request, "admin")
        out = deps.work_dir / "batch"
        if (
            not (out / "predictions.valid").exists()
            or not (out / "predictions.csv").exists()
        ):
            raise NotFound("No validated predictions file is available.")
        return PlainTextResponse(
            (out / "predictions.csv").read_text(encoding="utf-8"),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
        )

    @r.get("/v1/results/videos")
    def results_videos(request: Request) -> dict[str, Any]:
        """Label and honest out-of-fold score for every training video."""
        need(request, "user")
        path = deps.work_dir / "results" / "videos_oof.csv"
        if not path.exists():
            raise NotFound("The per-video results have not been generated yet.")
        rows = pd.read_csv(path).to_dict(orient="records")
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return {
            "rows": rows,
            "thresholds": meta.get("thresholds", [cfg.verdict.low, cfg.verdict.high]),
            "model_version": meta.get("model_version"),
            "current_version": deps.registry.current(),
        }

    def _video_rows() -> list[dict[str, Any]] | None:
        path = deps.work_dir / "results" / "videos_oof.csv"
        if not path.exists():
            return None
        rows: list[dict[str, Any]] = pd.read_csv(path).to_dict(orient="records")
        return rows

    def _xlsx(with_batch: bool) -> Response:
        cur = deps.registry.current()
        manifest = deps.registry.manifest(cur) if cur else None
        rep = deps.work_dir / "batch" / "batch_report.json"
        batch = (
            json.loads(rep.read_text(encoding="utf-8"))
            if with_batch and rep.exists()
            else None
        )
        th = (manifest or {}).get("thresholds")
        if isinstance(th, dict):
            low, high = float(th["low"]), float(th["high"])
        elif isinstance(th, list | tuple) and len(th) == 2:
            low, high = float(th[0]), float(th[1])
        else:
            low, high = cfg.verdict.low, cfg.verdict.high
        return Response(
            results_workbook(manifest, batch, low, high, _video_rows()),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": 'attachment; filename="truthlens_results.xlsx"'
            },
        )

    @r.get("/v1/results/xlsx")
    def results_xlsx(request: Request) -> Response:
        """Everything: model summary, comparison, batch predictions and all videos."""
        need(request, "admin")
        return _xlsx(with_batch=True)

    @r.get("/v1/results/videos/xlsx")
    def results_videos_xlsx(request: Request) -> Response:
        """Model summary, comparison and the per-video results (no test predictions)."""
        need(request, "user")
        return _xlsx(with_batch=False)

    _ = has_video_magic  # re-exported for tests
    return r
