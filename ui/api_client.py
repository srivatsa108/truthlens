"""The only place the UI talks to the API. The key lives in session state only."""

from __future__ import annotations

from typing import Any

import requests


class ApiError(Exception):
    """A message that is safe to show to the user."""


class ApiClient:
    def __init__(self, base_url: str, key: str, visitor: str = "") -> None:
        self._base = base_url.rstrip("/")
        self._headers = {"X-API-Key": key}
        if visitor:
            self._headers["X-Visitor"] = visitor

    def _call(self, method: str, path: str, **kw: Any) -> requests.Response:
        try:
            r = requests.request(
                method,
                self._base + path,
                headers=self._headers,
                timeout=kw.pop("timeout", 30),
                **kw,
            )
        except requests.RequestException as exc:
            raise ApiError(
                "Cannot reach the TruthLens service. Is it running?"
            ) from exc
        if r.status_code >= 400:
            try:
                msg = r.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                msg = "The request failed."
            raise ApiError(msg)
        return r

    def me(self) -> dict[str, Any]:
        return self._call("GET", "/v1/me").json()  # type: ignore[no-any-return]

    def folders(self) -> list[dict[str, Any]]:
        return self._call("GET", "/v1/folders").json()  # type: ignore[no-any-return]

    def start_job(self, kind: str, params: dict[str, Any] | None = None) -> str:
        return str(
            self._call(
                "POST", f"/v1/jobs/{kind}", json={"params": params or {}}
            ).json()["job_id"]
        )

    def job(self, job_id: str) -> dict[str, Any]:
        return self._call("GET", f"/v1/jobs/{job_id}").json()  # type: ignore[no-any-return]

    def cancel(self, job_id: str) -> None:
        self._call("DELETE", f"/v1/jobs/{job_id}")

    def latest(self, kind: str) -> dict[str, Any] | None:
        try:
            return self._call("GET", f"/v1/job-latest/{kind}").json()  # type: ignore[no-any-return]
        except ApiError:
            return None

    def report(self, kind: str) -> dict[str, Any]:
        return self._call("GET", f"/v1/reports/{kind}").json()  # type: ignore[no-any-return]

    def model_summary(self) -> dict[str, Any]:
        return self._call("GET", "/v1/model-summary").json()  # type: ignore[no-any-return]

    def video_results_xlsx(self) -> bytes:
        return self._call("GET", "/v1/results/videos/xlsx").content

    def video_results(self) -> dict[str, Any]:
        return self._call("GET", "/v1/results/videos").json()  # type: ignore[no-any-return]

    def models(self) -> dict[str, Any]:
        return self._call("GET", "/v1/models").json()  # type: ignore[no-any-return]

    def verify(self, version: str) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = self._call(
            "POST", "/v1/models/verify", json={"version": version}
        ).json()["checks"]
        return checks

    def promote(self, version: str) -> None:
        self._call("POST", "/v1/models/promote", json={"version": version})

    def rollback(self) -> str:
        return str(self._call("POST", "/v1/models/rollback").json()["current"])

    def freeze(self, frozen: bool, phrase: str = "") -> None:
        self._call("POST", "/v1/freeze", json={"frozen": frozen, "phrase": phrase})

    def config(self) -> dict[str, Any]:
        return self._call("GET", "/v1/config").json()  # type: ignore[no-any-return]

    def batch_csv(self) -> bytes:
        return self._call("GET", "/v1/batch/csv").content

    def results_xlsx(self) -> bytes:
        return self._call("GET", "/v1/results/xlsx").content

    def analyze_url(self, url: str, stability: bool = False) -> dict[str, Any]:
        r = self._call(
            "POST", "/v1/analyze-url", json={"url": url, "stability": stability},
            timeout=300,
        )  # fmt: skip
        return r.json()  # type: ignore[no-any-return]

    def feedback(
        self, fields: dict[str, str], video: tuple[str, bytes] | None = None
    ) -> dict[str, Any]:
        files = {"file": (video[0], video[1], "video/mp4")} if video else None
        r = self._call("POST", "/v1/feedback", data=fields, files=files, timeout=120)
        return r.json()  # type: ignore[no-any-return]

    def analyze(
        self, name: str, data: bytes, stability: bool = False
    ) -> dict[str, Any]:
        r = self._call(
            "POST", "/v1/analyze", params={"stability": str(stability).lower()},
            files={"file": (name, data, "video/mp4")}, timeout=300,
        )  # fmt: skip
        return r.json()  # type: ignore[no-any-return]
