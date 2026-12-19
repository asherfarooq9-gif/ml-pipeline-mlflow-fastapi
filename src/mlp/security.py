"""Small, dependency-free request protections for the API: body cap, token bucket, key check.

Threat model: a single-node demo service. These are cheap guards against oversized payloads,
brute-forcing the API key and request floods from one client; they are not a substitute for a
reverse proxy / WAF / distributed rate limiter in front of a real deployment.
"""

from __future__ import annotations

import hmac
import ipaddress
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, MutableMapping
from typing import Any

from fastapi import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

API_KEY_HEADER = "x-api-key"
MIN_KEY_LENGTH = 16
MAX_TRACKED_CLIENTS = 10_000
TOO_LARGE = "request body too large"


def is_loopback(host: str) -> bool:
    """True for localhost / 127.0.0.0/8 / ::1."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def keys_match(supplied: str | None, expected: str) -> bool:
    """Constant-time comparison of the supplied and expected key."""
    if supplied is None:
        return False
    return hmac.compare_digest(supplied.encode(), expected.encode())


class TokenBucket:
    """Per-client token bucket: ``rate_per_minute`` sustained, ``burst`` instantaneous."""

    def __init__(
        self,
        rate_per_minute: float,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate = rate_per_minute / 60.0
        self._burst = float(burst)
        self._clock = clock
        self._lock = threading.Lock()
        self._state: OrderedDict[str, tuple[float, float]] = OrderedDict()  # tokens, last seen

    def allow(self, client: str) -> tuple[bool, float]:
        """Spend one token. Returns (allowed, seconds_until_next_token)."""
        now = self._clock()
        with self._lock:
            tokens, last = self._state.pop(client, (self._burst, now))
            tokens = min(self._burst, tokens + (now - last) * self._rate)
            allowed = tokens >= 1.0
            if allowed:
                tokens -= 1.0
            self._state[client] = (tokens, now)  # most recently used goes last
            while len(self._state) > MAX_TRACKED_CLIENTS:
                self._state.popitem(last=False)  # bounded memory: drop least recently seen
            retry = 0.0 if allowed else (1.0 - tokens) / self._rate
        return allowed, retry


class BodyLimitMiddleware:
    """Reject request bodies over ``max_bytes`` with 413, counting bytes as they stream in.

    Content-Length is checked up front for a cheap early reject, but is never trusted: the
    streamed byte count is what enforces the cap (chunked requests have no Content-Length).
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            await self._reject(scope, receive, send)
            return

        seen = 0

        async def counting_receive() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    # FastAPI's HTTPException passes through its body-parsing error handling
                    # (a plain Exception would be rewritten to 400) and renders as 413.
                    raise HTTPException(status_code=413, detail=TOO_LARGE)
            return message

        await self.app(scope, counting_receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse({"detail": TOO_LARGE}, status_code=413)
        await response(scope, receive, send)


def client_id(scope: MutableMapping[str, Any]) -> str:
    """Peer address as seen by the server (X-Forwarded-For is deliberately NOT trusted)."""
    client = scope.get("client")
    return str(client[0]) if client else "unknown"


class GuardMiddleware:
    """Rate limit + API key for the protected paths, enforced before any body parsing.

    Doing this in ASGI (not as FastAPI dependencies) matters: FastAPI parses the body before it
    solves dependencies, so malformed-JSON requests would otherwise skip both checks.

    * No key configured: every request spends a token from the per-client bucket.
    * Key configured: the key is checked first. A valid key spends from the main bucket; an
      invalid one spends from a stricter failed-attempt bucket, so a flood of bad keys throttles
      the attacker (401 then 429) without starving legitimate key holders that share an address.
    """

    def __init__(
        self,
        app: ASGIApp,
        paths: frozenset[str],
        bucket: TokenBucket,
        failed_bucket: TokenBucket,
        secret: str | None,
    ) -> None:
        self.app = app
        self.paths = paths
        self.bucket = bucket
        self.failed_bucket = failed_bucket
        self.secret = secret

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return
        who = client_id(scope)
        if self.secret is None:
            allowed, retry = self.bucket.allow(who)
            rejection = None if allowed else self._too_many(retry)
        else:
            supplied = dict(scope["headers"]).get(API_KEY_HEADER.encode())
            ok = keys_match(
                supplied.decode("latin-1") if supplied is not None else None, self.secret
            )
            if ok:
                allowed, retry = self.bucket.allow(who)
                rejection = None if allowed else self._too_many(retry)
            else:
                allowed, retry = self.failed_bucket.allow(who)
                rejection = (
                    JSONResponse({"detail": "invalid or missing API key"}, status_code=401)
                    if allowed
                    else self._too_many(retry)
                )
        if rejection is not None:
            await rejection(scope, receive, send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _too_many(retry: float) -> JSONResponse:
        return JSONResponse(
            {"detail": "rate limit exceeded"},
            status_code=429,
            headers={"Retry-After": str(max(1, int(retry) + 1))},
        )
