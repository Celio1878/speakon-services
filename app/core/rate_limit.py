"""In-memory sliding-window rate limiter and slowapi Limiter setup."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, status
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)


class SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window rate limiter for per-email and per-user quotas."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, *, limit: int, window_sec: float) -> None:
        """Record an event or raise HTTP 429 if limit within window_sec is exceeded."""
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            dq = self._buckets[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please try again later.",
                )
            dq.append(now)

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets (for isolated tests)."""
        with self._lock:
            self._buckets.clear()
