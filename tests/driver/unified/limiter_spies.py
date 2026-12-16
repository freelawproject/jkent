"""Rate-limiter test doubles shared across the unified-driver suites."""

from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import override

from jkent.driver.unified_driver.rate_limiter import NoopRateLimiter

if TYPE_CHECKING:
    from jkent.data_types import Request


class TrackingRateLimiter(NoopRateLimiter):
    """A never-throttling limiter that counts the requests it starts.

    A subclass rather than a proxy, so whatever else the worker asks of a
    limiter is the real ``NoopRateLimiter`` answer.
    """

    def __init__(self) -> None:
        super().__init__()
        self.gate_calls = 0

    @override
    async def _start(self, request: Request) -> float | None:
        self.gate_calls += 1
        return None
