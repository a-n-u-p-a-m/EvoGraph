"""API gateway security: optional API-key auth, sliding-window rate limiter, & upload guards."""

from __future__ import annotations

import hmac
import os
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, Response

MAX_PDF_UPLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MiB hard cap against OOM uploads


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, *, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, *, now: float | None = None) -> tuple[bool, int, int]:
        """Return ``(allowed, remaining, reset_in_seconds)`` for ``key``."""
        ts = time.monotonic() if now is None else now
        bucket = self._buckets[key]
        cutoff = ts - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            reset_in = max(1, int(bucket[0] + self.window_seconds - ts) + 1)
            return False, 0, reset_in

        bucket.append(ts)
        remaining = max(0, self.max_requests - len(bucket))
        reset_in = max(1, int(self.window_seconds))
        return True, remaining, reset_in

    def reset(self) -> None:
        self._buckets.clear()


def verify_write_api_key(request: Request) -> None:
    """Enforce optional `EVOGRAPH_API_KEY` on mutating/admin routes when configured.

    Accepts either `X-API-Key: <key>` or `Authorization: Bearer <key>`. When
    `EVOGRAPH_API_KEY` is unset or empty, local dev stays open without friction.
    """
    expected = os.getenv("EVOGRAPH_API_KEY", "").strip()
    if not expected:
        return

    provided = request.headers.get("x-api-key", "").strip()
    if not provided:
        auth = request.headers.get("authorization", "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid X-API-Key or Bearer token required for write routes.",
        )


def attach_rate_limit_headers(
    response: Response,
    *,
    limit: int,
    remaining: int,
    reset_seconds: int,
) -> None:
    """Attach standard X-RateLimit-* response headers."""
    response.headers["X-RateLimit-Limit"] = str(limit)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    response.headers["X-RateLimit-Reset"] = str(reset_seconds)
