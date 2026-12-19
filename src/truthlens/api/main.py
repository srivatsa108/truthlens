"""FastAPI application factory: middleware, error handling, routes."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from truthlens.api.routes import build_router
from truthlens.api.security import AuthGuard
from truthlens.bootstrap import Deps, build_deps
from truthlens.errors import TruthLensError
from truthlens.logging_setup import get_logger

log = get_logger("truthlens.api")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def _error(status: int, code: str, message: str, request: Request) -> JSONResponse:
    rid = getattr(request.state, "request_id", "")
    return JSONResponse(
        {"error": {"code": code, "message": message, "request_id": rid}},
        status_code=status,
    )


def create_app(deps: Deps | None = None) -> FastAPI:
    deps = deps or build_deps()
    app = FastAPI(
        title="TruthLens API",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        debug=False,
    )
    guard = AuthGuard(
        deps.settings.user_key,
        deps.settings.admin_key,
        deps.settings.auth_disabled,
    )
    limiter = Limiter(key_func=get_remote_address, default_limits=["240/minute"])
    app.state.limiter = limiter
    app.state.deps = deps

    app.add_middleware(
        CORSMiddleware,
        allow_origins=deps.settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["X-API-Key", "Content-Type"],
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers[k] = v
        response.headers["X-Request-ID"] = request.state.request_id
        if "server" in response.headers:
            del response.headers["server"]
        log.info(
            "request",
            extra={
                "request_id": request.state.request_id,
                "method": request.method,
                "route": request.url.path
                if not request.url.path.startswith("/v1/jobs/")
                else "/v1/jobs/{id}",
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        )
        return response

    @app.exception_handler(TruthLensError)
    async def _app_error(request: Request, exc: TruthLensError) -> JSONResponse:
        return _error(exc.status_code, exc.code, exc.message, request)

    @app.exception_handler(RequestValidationError)
    async def _validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error(422, "invalid_input", "The request was not valid.", request)

    @app.exception_handler(RateLimitExceeded)
    async def _rate(request: Request, exc: RateLimitExceeded) -> JSONResponse:
        return _error(
            429, "too_many_requests", "Too many requests. Slow down.", request
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception(
            "unhandled", extra={"request_id": getattr(request.state, "request_id", "")}
        )
        return _error(500, "internal_error", "Something went wrong.", request)

    app.include_router(build_router(deps, guard, limiter))
    return app


def app_factory() -> FastAPI:  # uvicorn --factory truthlens.api.main:app_factory
    return create_app()
