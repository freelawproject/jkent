"""The pool worker against rate-limit lanes: gate, then claim.

A worker claims a request only for a lane that can send it now, so a lane
that is waiting holds no worker and no request. Under test, with real
limiters and a lane-aware queue fake:

- a ready lane's less urgent request goes out while a more urgent one waits
  on its lane, and the waiting lane's requests still go out in order, one
  per interval;
- a reactive lane has one request in flight however many workers the pool
  has, and the rest of the pool keeps the other lanes moving meanwhile;
- a ``STRICTLY_SERIAL`` worker never overtakes: it takes the most urgent
  request and waits for that request's lane;
- a claimed request that is never sent (a skipped archive download) hands
  its lane's turn straight back;
- a pre-resolved request waits for no lane, even when none is ready;
- pushback reaches the request's own lane with the time it was sent.

The lane filter itself — which rows a set of lanes claims — is under test
against a real database in ``test_request_queue.py``.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from jkent.common.exceptions import HTTPResponseAssumptionException
from jkent.data_types import (
    DEFAULT_RATE_LIMIT,
    NO_RATE_LIMIT,
    DriverRequirement,
    HttpMethod,
    HTTPRequestParams,
    Request,
    Response,
)
from jkent.driver.unified_driver.rate_limiter import (
    CappedPaceLimiter,
    NoopRateLimiter,
    RateLimiter,
    RateLimiters,
    ReactivePaceLimiter,
)
from jkent.driver.unified_driver.transport import NoopHandle
from jkent.driver.unified_driver.worker import PoolWorker
from tests.driver.unified.test_worker import (
    NetworkAssertTransport,
    RecordingExecutor,
    RecordingSink,
    RecordingStorage,
    SkipArchiveHandler,
    StubScraper,
    _collabs,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from jkent.driver.unified_driver.transport import (
        AwaitCondition,
        QueuedRequest,
    )


def _request(
    name: str, *, lane: str | None = None, archive: bool = False
) -> Request:
    return Request(
        request=HTTPRequestParams(
            method=HttpMethod.GET, url=f"https://example.com/{name}"
        ),
        step="parse",
        rate_limit=lane,
        archive=archive,
        expected_type="pdf" if archive else None,
    )


class LaneQueue:
    """An in-memory queue that claims by priority within the lanes asked for."""

    def __init__(
        self,
        rows: list[tuple[int, Request]],
        *,
        preresolved: Collection[int] = (),
    ) -> None:
        # (priority, request), ids in insertion order.
        self._pending = dict(enumerate(rows, start=1))
        # Ids whose response is already stored: claimable whatever lanes
        # are asked for, like the database's own dequeue.
        self._preresolved = set(preresolved)
        self._in_flight = 0
        self.asked: list[Collection[str] | None] = []

    async def get_next_request(
        self, lanes: Collection[str] | None = None
    ) -> tuple[int, Request, int | None, bool] | None:
        self.asked.append(lanes)
        claimable = [
            (priority, request_id)
            for request_id, (priority, request) in self._pending.items()
            if lanes is None
            or request_id in self._preresolved
            or (request.rate_limit or DEFAULT_RATE_LIMIT) in lanes
        ]
        if not claimable:
            return None
        _, request_id = min(claimable)
        _, request = self._pending.pop(request_id)
        self._in_flight += 1
        return (request_id, request, None, request_id in self._preresolved)

    async def seconds_until_next_pending(self) -> float | None:
        return 0.0 if self._pending else None

    @property
    def in_flight_count(self) -> int:
        return self._in_flight

    def request_done(self) -> None:
        self._in_flight -= 1

    async def restamp_request_start(self, request_id: int) -> None:
        return None


class TimedTransport:
    """Resolves after a per-URL delay, recording order and overlap."""

    def __init__(self, takes: dict[str, float] | None = None) -> None:
        self._takes = takes or {}
        self.order: list[str] = []
        self.finished: dict[str, float] = {}
        self.in_flight: dict[str, int] = {}
        self.most_in_flight: dict[str, int] = {}

    async def acquire(self, worker_id: int) -> object:
        return NoopHandle()

    async def release(self, worker_id: int) -> None:
        return None

    async def resolve(
        self,
        handle: object,
        queued: QueuedRequest,
        await_conditions: Sequence[AwaitCondition] = (),
    ) -> Response:
        request = queued.request
        name = request.request.url.rsplit("/", 1)[1]
        lane = request.rate_limit or DEFAULT_RATE_LIMIT
        self.order.append(name)
        self.in_flight[lane] = self.in_flight.get(lane, 0) + 1
        self.most_in_flight[lane] = max(
            self.most_in_flight.get(lane, 0), self.in_flight[lane]
        )
        try:
            await asyncio.sleep(self._takes.get(name, 0.0))
        finally:
            self.in_flight[lane] -= 1
        self.finished[name] = asyncio.get_running_loop().time()
        return Response(
            request=request,
            status_code=200,
            headers={},
            content=b"",
            text="",
            url=request.request.url,
        )


class _SerialScraper(StubScraper):
    driver_requirements = [DriverRequirement.STRICTLY_SERIAL]


def _workers(
    n: int,
    *,
    queue: LaneQueue,
    transport: Any,
    limiters: dict[str, RateLimiter],
    scraper: StubScraper | None = None,
    storage: Any = None,
    executor: RecordingExecutor | None = None,
    **kw: Any,
) -> list[PoolWorker]:
    collabs = _collabs(
        queue=queue,
        transport=transport,
        rate_limiters=RateLimiters(
            {
                DEFAULT_RATE_LIMIT: NoopRateLimiter(),
                NO_RATE_LIMIT: NoopRateLimiter(),
                **limiters,
            }
        ),
        executor=executor or RecordingExecutor(),
        storage=storage or RecordingStorage(),
        stop_event=asyncio.Event(),
        scraper=scraper or StubScraper(),
        **kw,
    )
    return [PoolWorker(i, collabs) for i in range(n)]


def _paced_and_free_rows() -> list[tuple[int, Request]]:
    """Three urgent requests on the paced default lane, three others free."""
    return [
        *((1, _request(f"paced{i}")) for i in range(3)),
        *((9, _request(f"free{i}", lane=NO_RATE_LIMIT)) for i in range(3)),
    ]


async def test_a_ready_lane_goes_ahead_while_a_more_urgent_one_waits() -> None:
    queue = LaneQueue(_paced_and_free_rows())
    transport = TimedTransport()
    (worker,) = _workers(
        1,
        queue=queue,
        transport=transport,
        limiters={DEFAULT_RATE_LIMIT: CappedPaceLimiter(0.1)},
    )

    await asyncio.wait_for(worker.run(), timeout=5)

    # The first paced request takes the lane's open slot. While the lane
    # waits out its interval the free lane drains; the paced ones follow in
    # their own order as their slots come up.
    assert transport.order == [
        "paced0",
        "free0",
        "free1",
        "free2",
        "paced1",
        "paced2",
    ]
    # Every claim after the first named only the lanes that could send.
    assert [NO_RATE_LIMIT] in queue.asked


class _PreresolvedStorage(RecordingStorage):
    async def load_preresolved_response(
        self, request_id: int, request: Request
    ) -> Response:
        return Response(
            request=request,
            status_code=200,
            headers={},
            content=b"",
            text="",
            url=request.request.url,
        )


async def test_a_preresolved_request_waits_for_no_lane() -> None:
    # Both lanes rest for a minute after their first send; the stored
    # response behind them needs neither.
    queue = LaneQueue(
        [
            (1, _request("paced0")),
            (1, _request("free0", lane=NO_RATE_LIMIT)),
            (5, _request("stored")),
        ],
        preresolved=[3],
    )
    executor = RecordingExecutor()
    (worker,) = _workers(
        1,
        queue=queue,
        transport=TimedTransport(),
        limiters={
            DEFAULT_RATE_LIMIT: CappedPaceLimiter(60.0),
            NO_RATE_LIMIT: CappedPaceLimiter(60.0),
        },
        storage=_PreresolvedStorage(),
        executor=executor,
    )

    await asyncio.wait_for(worker.run(), timeout=5)

    assert executor.completed == [1, 2, 3]
    # Claimed with no lane ready to ask for.
    assert [] in queue.asked


async def test_a_waiting_lane_holds_no_worker_and_no_request() -> None:
    # Four workers, one slow lane: under claim-then-gate each would claim a
    # paced request and queue behind the limiter holding it.
    queue = LaneQueue([(1, _request(f"paced{i}")) for i in range(3)])
    transport = TimedTransport()
    limiter = CappedPaceLimiter(0.1)
    workers = _workers(
        4,
        queue=queue,
        transport=transport,
        limiters={DEFAULT_RATE_LIMIT: limiter},
    )
    held: list[int] = []
    reserve = limiter._reserve

    def counting_reserve() -> None:
        reserve()
        held.append(queue.in_flight_count)

    limiter._reserve = counting_reserve  # type: ignore[method-assign]

    await asyncio.wait_for(
        asyncio.gather(*(w.run() for w in workers)), timeout=5
    )

    assert transport.order == ["paced0", "paced1", "paced2"]
    # Each request was claimed alone, when its slot had come up.
    assert held == [1, 1, 1]


async def test_a_reactive_lane_takes_one_worker_and_leaves_the_rest() -> None:
    queue = LaneQueue(
        [
            *((1, _request(f"file{i}", lane="downloads")) for i in range(3)),
            *((5, _request(f"page{i}")) for i in range(6)),
        ]
    )
    transport = TimedTransport({f"file{i}": 0.1 for i in range(3)})
    workers = _workers(
        4,
        queue=queue,
        transport=transport,
        limiters={"downloads": ReactivePaceLimiter(0.0)},
    )

    await asyncio.wait_for(
        asyncio.gather(*(w.run() for w in workers)), timeout=5
    )

    assert transport.most_in_flight["downloads"] == 1
    assert sorted(transport.order) == sorted(
        [f"file{i}" for i in range(3)] + [f"page{i}" for i in range(6)]
    )
    # The pages did not wait for the downloads, though the downloads are
    # the more urgent work: all six were done before the second file was.
    assert (
        max(transport.finished[f"page{i}"] for i in range(6))
        < (transport.finished["file1"])
    )


async def test_strictly_serial_never_overtakes() -> None:
    queue = LaneQueue(_paced_and_free_rows())
    transport = TimedTransport()
    (worker,) = _workers(
        1,
        queue=queue,
        transport=transport,
        limiters={DEFAULT_RATE_LIMIT: CappedPaceLimiter(0.05)},
        scraper=_SerialScraper(),
    )

    await asyncio.wait_for(worker.run(), timeout=5)

    assert transport.order == [
        "paced0",
        "paced1",
        "paced2",
        "free0",
        "free1",
        "free2",
    ]
    # It never asked for particular lanes.
    assert set(queue.asked) == {None}


async def test_a_request_never_sent_hands_its_turn_back() -> None:
    # A reactive lane with a long rest: had the skipped download used its
    # turn, the lane would be resting now.
    limiter = ReactivePaceLimiter(60.0)
    queue = LaneQueue([(1, _request("file", lane="downloads", archive=True))])
    handler = SkipArchiveHandler()
    (worker,) = _workers(
        1,
        queue=queue,
        transport=NetworkAssertTransport(),
        limiters={"downloads": limiter},
        archive_handler=handler,
    )

    await asyncio.wait_for(worker.run(), timeout=5)

    assert handler.should_download_calls == 1
    assert limiter.ready_in() == 0


class _RecordingCappedLimiter(CappedPaceLimiter):
    def __init__(self, seconds: float) -> None:
        super().__init__(seconds)
        self.reports: list[tuple[int, float | None]] = []

    @override
    def record_response(
        self,
        status_code: int,
        *,
        retry_after: float | None = None,
        url: str | None = None,
        sent_at: float | None = None,
    ) -> None:
        self.reports.append((status_code, sent_at))


class _ThrottlingTransport(TimedTransport):
    @override
    async def resolve(
        self,
        handle: object,
        queued: QueuedRequest,
        await_conditions: Sequence[AwaitCondition] = (),
    ) -> Response:
        raise HTTPResponseAssumptionException(
            429, [200], queued.request.request.url
        )


class _GiveUpStorage(RecordingStorage):
    @override
    async def handle_retry(
        self, request_id: int, error: Exception
    ) -> float | None:
        return None


async def test_pushback_reaches_its_lane_with_the_time_it_was_sent() -> None:
    limiter = _RecordingCappedLimiter(0.01)
    other = _RecordingCappedLimiter(0.01)
    queue = LaneQueue([(1, _request("page"))])
    (worker,) = _workers(
        1,
        queue=queue,
        transport=_ThrottlingTransport(),
        limiters={DEFAULT_RATE_LIMIT: limiter, "downloads": other},
        storage=_GiveUpStorage(),
        error_sink=RecordingSink(),
    )

    await asyncio.wait_for(worker.run(), timeout=5)

    assert [status for status, _ in limiter.reports] == [429]
    # Stamped by the limiter as the request started, on its own clock.
    assert limiter.reports[0][1] == limiter._last_start
    assert other.reports == []
