"""Single-worker job runner: queue limit, timeout, progress, cancel."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from truthlens.errors import Conflict, NotFound, TooManyRequests, TruthLensError
from truthlens.jobs.store import JobStore
from truthlens.logging_setup import get_logger

log = get_logger("truthlens.jobs")


class JobCancelled(TruthLensError):
    code = "cancelled"


@dataclass
class JobContext:
    job_id: str
    params: dict[str, Any]
    store: JobStore
    timeout_s: int
    started: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def cancelled(self) -> bool:
        return (
            self.cancel_event.is_set() or (time.time() - self.started) > self.timeout_s
        )

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled("Cancelled.")
        if (time.time() - self.started) > self.timeout_s:
            raise JobCancelled("The job exceeded its time limit.")

    def progress(self, frac: float, message: str = "") -> None:
        self.check()
        self.store.update(
            self.job_id, progress=round(min(max(frac, 0.0), 1.0), 4), message=message
        )

    def log(self, line: str) -> None:
        self.store.append_log(self.job_id, line)


Handler = Callable[[JobContext], dict[str, Any]]


class JobRunner:
    def __init__(
        self,
        store: JobStore,
        handlers: dict[str, Handler],
        queue_limit: int,
        timeout_s: int,
        autostart: bool = True,
    ) -> None:
        self._store, self._handlers = store, handlers
        self._limit, self._timeout = queue_limit, timeout_s
        self._q: queue.Queue[JobContext] = queue.Queue()
        self._ctx: dict[str, JobContext] = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="job-worker"
        )
        if autostart:
            self._thread.start()

    def types(self) -> list[str]:
        return sorted(self._handlers)

    def submit(self, job_type: str, params: dict[str, Any] | None = None) -> str:
        if job_type not in self._handlers:
            raise NotFound("Unknown job type.")
        with self._lock:
            if self._store.count_active() >= self._limit:
                raise TooManyRequests("Too many jobs are waiting; try again later.")
            job_id = self._store.create(job_type)
            ctx = JobContext(job_id, params or {}, self._store, self._timeout)
            self._ctx[job_id] = ctx
        self._q.put(ctx)
        return job_id

    def cancel(self, job_id: str) -> None:
        job = self._store.get(job_id)
        if job is None:
            raise NotFound("Unknown job.")
        if job["status"] not in {"queued", "running"}:
            raise Conflict("The job has already finished.")
        ctx = self._ctx.get(job_id)
        if ctx:
            ctx.cancel_event.set()
        if job["status"] == "queued":
            self._store.update(job_id, status="cancelled", finished=time.time())

    def _loop(self) -> None:
        while True:
            ctx = self._q.get()
            job = self._store.get(ctx.job_id)
            if job is None or job["status"] == "cancelled":
                continue
            ctx.started = time.time()
            self._store.update(ctx.job_id, status="running", started=ctx.started)
            try:
                result = self._handlers[job["type"]](ctx)
                self._store.update(
                    ctx.job_id,
                    status="done",
                    progress=1.0,
                    result=result,
                    finished=time.time(),
                )
            except JobCancelled as exc:
                self._store.update(
                    ctx.job_id,
                    status="cancelled",
                    error=exc.message,
                    finished=time.time(),
                )
            except TruthLensError as exc:
                if ctx.cancel_event.is_set():
                    self._store.update(
                        ctx.job_id,
                        status="cancelled",
                        error="Cancelled.",
                        finished=time.time(),
                    )
                else:
                    self._store.update(
                        ctx.job_id,
                        status="failed",
                        error=exc.message,
                        finished=time.time(),
                    )
            except Exception:  # noqa: BLE001
                log.exception("job crashed", extra={"job_type": job["type"]})
                self._store.update(
                    ctx.job_id,
                    status="failed",
                    error="The job failed unexpectedly.",
                    finished=time.time(),
                )
