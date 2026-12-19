"""A small in-memory sliding-window rate limit per client address.

Good enough for a single-replica demo. Several replicas would each keep their
own count; a shared store such as Redis would be needed for a strict limit.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from starlette.requests import Request


def client_key(request: Request) -> str:
    # Behind the Hugging Face or Kubernetes proxy every request comes from the
    # proxy's address, so prefer the original client from X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class SlidingWindowLimiter:
    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        hits = self._hits[key]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if len(hits) >= self.max_requests:
            return False
        hits.append(now)
        return True
