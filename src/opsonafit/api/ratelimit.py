"""A small in-memory sliding-window rate limit per client address.

Meant for one replica. Several replicas would each keep their
own count; a shared store such as Redis would be needed for a strict limit.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque

from starlette.requests import Request

logger = logging.getLogger("opsonafit.ratelimit")


def client_key(request: Request, trusted_hops: int = 1) -> str:
    """The client address to count requests by.

    Behind the Hugging Face or Kubernetes proxy every request comes from the
    proxy's address, so the original client is read from X-Forwarded-For.
    A visitor can send that header too, and proxies append to it rather than
    replace it, so only the entries added by our own proxies can be trusted:
    the last `trusted_hops` ones. The client is the entry `trusted_hops` from
    the end. With 0 hops the header is ignored.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    parts = [p.strip() for p in forwarded.split(",") if p.strip()]
    if trusted_hops > 0 and parts:
        _note_hops(len(parts))
        return parts[-trusted_hops] if len(parts) >= trusted_hops else parts[0]
    return request.client.host if request.client else "unknown"


_seen_lengths: set[int] = set()


def _note_hops(count: int) -> None:
    # Log how many addresses the header carries (never the addresses), so the
    # number of proxies in front of the app can be checked in its logs.
    if count not in _seen_lengths and len(_seen_lengths) < 5:
        _seen_lengths.add(count)
        logger.info("X-Forwarded-For seen with %d address(es)", count)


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
