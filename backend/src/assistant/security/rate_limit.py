"""Per-user token-bucket rate limiting (spec §4).

Each user gets a bucket sized by their role's `RATE_LIMIT_<ROLE>` setting
(`capacity/refill_seconds`): it holds up to `capacity` requests and refills
completely over `refill_seconds`, at a steady rate. Buckets live in memory, so
they reset when the server restarts and aren't shared between processes.
"""

import math
import threading
import time
from collections.abc import Callable
from typing import Annotated

import structlog
from fastapi import Depends, Request

from assistant.config import RateLimit, Settings
from assistant.errors import RateLimitedError
from assistant.security.auth import CurrentUser, User

Clock = Callable[[], float]

log = structlog.get_logger(__name__)


class TokenBucket:
    """Starts full; each request takes one token; tokens refill continuously."""

    def __init__(self, limit: RateLimit, now: float) -> None:
        self.capacity = float(limit.capacity)
        self.rate = limit.capacity / limit.refill_seconds  # tokens per second
        self.tokens = self.capacity
        self.updated = now

    def take(self, now: float) -> float:
        """Take a token and return 0, or return the seconds until one is available."""
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.updated = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) / self.rate


class RateLimiter:
    """One bucket per username, sized by the user's role."""

    def __init__(self, settings: Settings, clock: Clock = time.monotonic) -> None:
        self._settings = settings
        self._clock = clock
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def check(self, user: User) -> None:
        """Count one request; raise `RateLimitedError` if the user's bucket is empty."""
        with self._lock:
            now = self._clock()
            bucket = self._buckets.get(user.username)
            if bucket is None:
                bucket = TokenBucket(self._settings.rate_limit_for(user.role), now)
                self._buckets[user.username] = bucket
            wait = bucket.take(now)
        if wait > 0:
            # Whole seconds, rounded up, so retrying after `retry_after` succeeds.
            retry_after = max(1, math.ceil(wait))
            log.warning("rate_limited", retry_after=retry_after)
            raise RateLimitedError(retry_after)


def rate_limiter(request: Request) -> RateLimiter:
    """The limiter `create_app` attached to the app."""
    return request.app.state.rate_limiter


async def rate_limited_user(
    user: CurrentUser, limiter: Annotated[RateLimiter, Depends(rate_limiter)]
) -> User:
    """The signed-in user, after counting this request against their rate limit.

    Use it on the chat routes in place of `CurrentUser`. Async for the same reason
    as `current_user`: log lines keep the user and role it bound.
    """
    limiter.check(user)
    return user


RateLimitedUser = Annotated[User, Depends(rate_limited_user)]
