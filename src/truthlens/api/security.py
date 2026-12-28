"""API-key auth with two roles, constant-time compare and failure lockout.

On an open site (auth disabled) anyone is a "user"; "admin" always needs its key.
"""

from __future__ import annotations

import hmac
import threading
import time
from typing import Literal

from fastapi import Request

from truthlens.errors import AuthRequired, Forbidden, TooManyRequests

Role = Literal["user", "admin"]
MAX_FAILURES = 10
WINDOW_S = 60
LOCK_S = 60


class AuthGuard:
    def __init__(self, user_key: str, admin_key: str, disabled: bool = False) -> None:
        self.disabled = disabled
        self._user = user_key.encode()
        self._admin = admin_key.encode()
        self._fails: dict[str, list[float]] = {}
        self._locked: dict[str, float] = {}
        self._lock = threading.Lock()

    def role_for(self, presented: str | None, client: str) -> Role:
        """Valid keys are always served; failures are counted and throttled.

        Keys are long random strings (length enforced at start-up), so guessing one
        online is infeasible. Serving valid keys during a lockout keeps one person's
        typos from locking out everyone who shares one network address.
        """
        if self.disabled and not presented:
            return "user"
        key = (presented or "").encode()
        # Compare against both keys every time so timing does not reveal which matched.
        is_admin = bool(self._admin) and hmac.compare_digest(key, self._admin)
        is_user = bool(self._user) and hmac.compare_digest(key, self._user)
        if is_admin:
            return "admin"
        if is_user:
            return "user"
        now = time.time()
        with self._lock:
            if self._locked.get(client, 0) > now:
                raise TooManyRequests("Too many failed attempts. Try again later.")
            recent = [t for t in self._fails.get(client, []) if now - t < WINDOW_S]
            recent.append(now)
            self._fails[client] = recent
            if len(recent) >= MAX_FAILURES:
                self._locked[client] = now + LOCK_S
                self._fails[client] = []
        raise AuthRequired("A valid API key is required.")


def visitor_id(request: Request) -> str:
    """Who to rate-limit: the address of the connection.

    Behind the HTTPS proxy, uvicorn replaces this with the visitor's address, and
    only for the proxy named in FORWARDED_ALLOW_IPS. No header is read here.
    """
    return request.client.host if request.client else "unknown"


def require_role(guard: AuthGuard, request: Request, minimum: Role) -> Role:
    role = guard.role_for(request.headers.get("x-api-key"), visitor_id(request))
    if minimum == "admin" and role != "admin":
        raise Forbidden("This action needs the admin key.")
    return role
