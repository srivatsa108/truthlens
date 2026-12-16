"""Job state in SQLite (survives restarts; results are files, not rows)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_COLS = "id,type,status,progress,message,log,created,started,finished,result,error"
_SELECT_ONE = "SELECT " + _COLS + " FROM jobs WHERE id=?"  # noqa: S608  # nosec B608 - constant


def _update_sql(sets: str) -> str:
    """`sets` only ever holds allowlisted column names (checked in update)."""
    return "UPDATE jobs SET " + sets + " WHERE id=?"  # noqa: S608  # nosec B608 - allowlisted


class JobStore:
    def __init__(self, db_path: Path | str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, type TEXT, status TEXT,"
            " progress REAL, message TEXT, log TEXT, created REAL, started REAL,"
            " finished REAL, result TEXT, error TEXT)"
        )
        # A job left "running" by a crashed process can never finish.
        self._db.execute(
            "UPDATE jobs SET status='failed', error='Interrupted by a restart.' "
            "WHERE status IN ('running','queued')"
        )
        self._db.commit()

    def create(self, job_type: str) -> str:
        job_id = uuid.uuid4().hex
        with self._lock:
            self._db.execute(
                "INSERT INTO jobs (id,type,status,progress,message,log,created) VALUES (?,?,?,?,?,?,?)",
                (job_id, job_type, "queued", 0.0, "", "", time.time()),
            )
            self._db.commit()
        return job_id

    def update(self, job_id: str, **fields: Any) -> None:
        if not set(fields) <= set(_COLS.split(",")) - {"id"}:
            raise ValueError("unknown job column")  # column names are never user input
        if "result" in fields:
            fields["result"] = json.dumps(fields["result"])
        sets = ",".join(f"{k}=?" for k in fields)
        with self._lock:
            self._db.execute(_update_sql(sets), (*fields.values(), job_id))
            self._db.commit()

    def append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE jobs SET log = log || ? WHERE id=?", (line + "\n", job_id)
            )
            self._db.commit()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(_SELECT_ONE, (job_id,)).fetchone()
        if row is None:
            return None
        d = dict(zip(_COLS.split(","), row, strict=True))
        d["result"] = json.loads(d["result"]) if d["result"] else None
        d["log_tail"] = "\n".join(d.pop("log").splitlines()[-30:])
        return d

    def latest(self, job_type: str, status: str = "done") -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT id FROM jobs WHERE type=? AND status=? ORDER BY created DESC LIMIT 1",
                (job_type, status),
            ).fetchone()
        return self.get(row[0]) if row else None

    def count_active(self) -> int:
        with self._lock:
            n = self._db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')"
            ).fetchone()[0]
        return int(n)
