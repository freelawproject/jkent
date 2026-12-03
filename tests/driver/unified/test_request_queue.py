"""Dequeue-ordering contract for the unified driver's RequestQueue.

``dequeue_next_request`` orders pending rows by ``priority`` ascending, then by
``id`` ascending — so lower priority values come out first, and ties
within a priority come out FIFO (insertion order). These tests enqueue via
``RequestQueue.insert_root_request`` and drain with ``get_next_request``.

Asked for particular rate-limit lanes, a dequeue claims the same way among
the rows in those lanes only, and leaves every other row pending.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import sqlalchemy as sa

from jkent.data_types import (
    NO_RATE_LIMIT,
    BaseScraper,
    CappedPace,
    HttpMethod,
    HTTPRequestParams,
    RateLimitTable,
    Request,
    ScraperConfigError,
)
from jkent.driver.database_engine.enums import RequestStatus
from jkent.driver.database_engine.models import Request as RequestRow
from jkent.driver.database_engine.sql_manager import SQLManager
from jkent.driver.unified_driver.persistence import RequestQueue
from tests.db_queries import fetch_requests, get_request_row

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


def _request(url: str, priority: int) -> Request:
    """A distinct-URL navigating request at ``priority``."""
    return Request(
        request=HTTPRequestParams(method=HttpMethod.GET, url=url),
        step="parse_detail",
        current_location=url,
        priority=priority,
    )


async def _drain_urls(queue: RequestQueue) -> list[str]:
    """Dequeue everything and return the URLs in dequeue order."""
    urls: list[str] = []
    while (dequeued := await queue.get_next_request()) is not None:
        _request_id, restored, _parent_id, _preresolved = dequeued
        urls.append(restored.request.url)
    return urls


async def test_seconds_until_next_pending_reports_readiness(
    sql_manager: SQLManager,
) -> None:
    """Empty -> None; a ready row -> 0.0; all-in-progress -> None."""
    queue = RequestQueue(sql_manager)
    assert await queue.seconds_until_next_pending() is None  # empty

    await queue.insert_root_request(_request("https://example.com/a", 1))
    assert await queue.seconds_until_next_pending() == 0.0  # ready now

    dequeued = await queue.get_next_request()  # -> in_progress
    assert dequeued is not None
    assert await queue.seconds_until_next_pending() is None  # none pending


async def test_seconds_until_next_pending_reflects_retry_backoff(
    sql_manager: SQLManager,
) -> None:
    """A request scheduled for a future retry yields a positive delay."""
    queue = RequestQueue(sql_manager)
    await queue.insert_root_request(_request("https://example.com/a", 1))
    dequeued = await queue.get_next_request()
    assert dequeued is not None
    request_id = dequeued[0]

    # Schedule a retry ~30s out: a pending row with a future started_at,
    # which the dequeue skips but seconds_until_next_pending must surface.
    await sql_manager.schedule_retry(request_id, 30.0, 30.0, "boom")

    delay = await queue.seconds_until_next_pending()
    assert delay is not None
    assert 0.0 < delay <= 31.0


async def test_restamp_request_start_moves_started_at(
    sql_manager: SQLManager, claim: Callable[[int], Awaitable[None]]
) -> None:
    """restamp_request_start re-stamps started_at to now.

    The retry pushes started_at ~30s out first, so the restamp has to pull it
    backwards: a restamp that writes nothing leaves it in the future. The
    row is re-claimed in between, as its retry's dequeue would.
    """
    queue = RequestQueue(sql_manager)
    await queue.insert_root_request(_request("https://example.com/a", 1))
    dequeued = await queue.get_next_request()
    assert dequeued is not None
    request_id = dequeued[0]
    await sql_manager.schedule_retry(request_id, 30.0, 30.0, "boom")
    await claim(request_id)

    before = await get_request_row(sql_manager, request_id)
    await queue.restamp_request_start(request_id)
    after = await get_request_row(sql_manager, request_id)

    assert before is not None and after is not None
    assert before.started_at is not None and after.started_at is not None
    assert after.started_at < before.started_at


async def test_release_request_returns_a_claim_to_pending(
    sql_manager: SQLManager,
) -> None:
    """A released claim is claimable again; a finished row stays finished."""
    queue = RequestQueue(sql_manager)
    await queue.insert_root_request(_request("https://example.com/a", 1))
    dequeued = await queue.get_next_request()
    assert dequeued is not None
    request_id = dequeued[0]

    await queue.release_request(request_id)

    again = await queue.get_next_request()
    assert again is not None and again[0] == request_id
    await sql_manager.mark_request_completed(request_id)
    await queue.release_request(request_id)
    row = await get_request_row(sql_manager, request_id)
    assert row is not None and row.status is RequestStatus.COMPLETED


async def test_dequeues_in_ascending_priority_order(
    sql_manager: SQLManager,
) -> None:
    """Requests dequeue lowest-priority-value first, regardless of insert order."""
    queue = RequestQueue(sql_manager)

    await queue.insert_root_request(_request("https://example.com/p9", 9))
    await queue.insert_root_request(_request("https://example.com/p1", 1))
    await queue.insert_root_request(_request("https://example.com/p5", 5))

    assert await _drain_urls(queue) == [
        "https://example.com/p1",
        "https://example.com/p5",
        "https://example.com/p9",
    ]


async def test_same_priority_dequeues_fifo(sql_manager: SQLManager) -> None:
    """Requests at the same priority dequeue FIFO (by id)."""
    queue = RequestQueue(sql_manager)

    urls = [f"https://example.com/same/{i}" for i in range(5)]
    for url in urls:
        await queue.insert_root_request(_request(url, 5))

    assert await _drain_urls(queue) == urls


async def test_priority_then_fifo_within_priority(
    sql_manager: SQLManager,
) -> None:
    """Across mixed priorities, FIFO is preserved within each priority band."""
    queue = RequestQueue(sql_manager)

    # Interleave priorities; insertion order recorded per priority band.
    await queue.insert_root_request(_request("https://example.com/a", 5))
    await queue.insert_root_request(_request("https://example.com/b", 1))
    await queue.insert_root_request(_request("https://example.com/c", 5))
    await queue.insert_root_request(_request("https://example.com/d", 1))
    await queue.insert_root_request(_request("https://example.com/e", 5))

    assert await _drain_urls(queue) == [
        "https://example.com/b",  # priority 1, enqueued first
        "https://example.com/d",  # priority 1, enqueued second
        "https://example.com/a",  # priority 5, enqueued first
        "https://example.com/c",  # priority 5, enqueued second
        "https://example.com/e",  # priority 5, enqueued third
    ]


async def test_in_flight_count_tracks_claims(
    sql_manager: SQLManager,
) -> None:
    """The claim discipline: dequeue raises the count, request_done lowers it.

    The pinned worker pool retires on ``in_flight_count == 0`` with an empty
    queue, so the invariants are: a successful dequeue holds a claim until
    the caller's ``request_done``; an empty dequeue is claim-neutral.
    """
    queue = RequestQueue(sql_manager)
    assert queue.in_flight_count == 0

    await queue.insert_root_request(_request("https://example.com/one", 5))
    dequeued = await queue.get_next_request()
    assert dequeued is not None
    assert queue.in_flight_count == 1

    # An empty dequeue must not leak a claim.
    assert await queue.get_next_request() is None
    assert queue.in_flight_count == 1

    queue.request_done()
    assert queue.in_flight_count == 0


# --- Claiming for particular lanes ----------------------------------------


class _LanedScraper(BaseScraper[dict[str, object]]):
    named_rate_limits = {
        "downloads": CappedPace(seconds=5),
        "search": CappedPace(seconds=1),
    }


def _laned(url: str, priority: int, lane: str | None) -> Request:
    return Request(
        request=HTTPRequestParams(method=HttpMethod.GET, url=url),
        step="parse_detail",
        current_location=url,
        priority=priority,
        rate_limit=lane,
    )


async def _laned_queue(sql_manager: SQLManager) -> RequestQueue:
    """Downloads most urgent, then a search, then two default-lane pages."""
    queue = RequestQueue(
        sql_manager, rate_limits=RateLimitTable.for_scraper(_LanedScraper)
    )
    for url, priority, lane in [
        ("https://example.com/page-b", 5, None),
        ("https://example.com/file-a", 1, "downloads"),
        ("https://example.com/page-a", 5, None),
        ("https://example.com/search", 3, "search"),
        ("https://example.com/file-b", 1, "downloads"),
        ("https://example.com/s3", 7, NO_RATE_LIMIT),
    ]:
        await queue.insert_root_request(_laned(url, priority, lane))
    return queue


async def _claim_url(queue: RequestQueue, lanes: list[str]) -> str | None:
    dequeued = await queue.get_next_request(lanes)
    return None if dequeued is None else dequeued.request.request.url


async def test_a_lane_filter_claims_only_from_those_lanes(
    sql_manager: SQLManager,
) -> None:
    queue = await _laned_queue(sql_manager)

    # The downloads are the most urgent work, but their lane was not asked
    # for: the best row of the lanes that were comes out instead.
    assert await _claim_url(queue, ["default", NO_RATE_LIMIT]) == (
        "https://example.com/page-b"
    )
    assert await _claim_url(queue, ["default", NO_RATE_LIMIT]) == (
        "https://example.com/page-a"
    )
    assert await _claim_url(queue, ["default", NO_RATE_LIMIT]) == (
        "https://example.com/s3"
    )
    assert await _claim_url(queue, ["default", NO_RATE_LIMIT]) is None
    # Nothing was claimed on the way to finding nothing.
    assert queue.in_flight_count == 3


async def test_a_lane_filter_keeps_priority_then_fifo_across_its_lanes(
    sql_manager: SQLManager,
) -> None:
    queue = await _laned_queue(sql_manager)
    lanes = ["search", "downloads"]

    assert [await _claim_url(queue, lanes) for _ in range(4)] == [
        "https://example.com/file-a",
        "https://example.com/file-b",
        "https://example.com/search",
        None,
    ]


async def test_no_lanes_claims_nothing_and_none_claims_any(
    sql_manager: SQLManager,
) -> None:
    queue = await _laned_queue(sql_manager)

    assert await queue.get_next_request([]) is None
    dequeued = await queue.get_next_request()
    assert dequeued is not None
    assert dequeued.request.request.url == "https://example.com/file-a"


async def test_a_lane_filter_still_claims_a_preresolved_row(
    sql_manager: SQLManager,
) -> None:
    """A pre-resolved row is never sent, so no lane holds it back.

    Even with no lane asked for, it is claimed in its turn.
    """
    queue = await _laned_queue(sql_manager)
    async with sql_manager.session_factory() as session:
        await session.execute(
            sa.update(RequestRow)
            .where(RequestRow.url == "https://example.com/file-b")
            .values(preresolved=True)
        )
        await session.commit()

    dequeued = await queue.get_next_request([])
    assert dequeued is not None
    assert dequeued.request.request.url == "https://example.com/file-b"
    assert dequeued.preresolved
    assert await queue.get_next_request([]) is None
    assert await _claim_url(queue, ["search"]) == "https://example.com/search"


async def test_a_lane_filter_skips_a_retry_still_in_backoff(
    sql_manager: SQLManager,
) -> None:
    queue = await _laned_queue(sql_manager)
    dequeued = await queue.get_next_request(["downloads"])
    assert dequeued is not None
    await sql_manager.schedule_retry(dequeued.request_id, 60.0, 60.0, "boom")

    assert await _claim_url(queue, ["downloads"]) == (
        "https://example.com/file-b"
    )
    assert await _claim_url(queue, ["downloads"]) is None


async def test_no_filter_keeps_priority_then_fifo_across_every_lane(
    sql_manager: SQLManager,
) -> None:
    queue = await _laned_queue(sql_manager)

    assert await _drain_urls(queue) == [
        "https://example.com/file-a",
        "https://example.com/file-b",
        "https://example.com/search",
        "https://example.com/page-b",
        "https://example.com/page-a",
        "https://example.com/s3",
    ]


async def test_no_filter_still_claims_a_row_in_a_lane_off_the_table(
    sql_manager: SQLManager,
) -> None:
    """A lane the queue's table does not name is claimed, and fails loudly.

    It cannot be left pending unclaimed: ``seconds_until_next_pending``
    counts every pending row, so the pool would wait on it forever. Claimed,
    it fails where its lane code is decoded, and the row is marked failed.
    """
    queue = await _laned_queue(sql_manager)
    bare = RequestQueue(sql_manager)  # default and none only

    claimed = [
        await _claim_url(bare, ["default", NO_RATE_LIMIT]) for _ in "abc"
    ]
    assert claimed[-1] == "https://example.com/s3"
    with pytest.raises(ScraperConfigError, match="has no lane"):
        await bare.get_next_request()

    failed = await fetch_requests(sql_manager, "failed")
    assert [row.url for row in failed] == ["https://example.com/file-a"]
    assert await _claim_url(queue, ["downloads"]) == (
        "https://example.com/file-b"
    )


async def test_no_filter_skips_a_retry_still_in_backoff(
    sql_manager: SQLManager,
) -> None:
    queue = await _laned_queue(sql_manager)
    dequeued = await queue.get_next_request()
    assert dequeued is not None
    assert dequeued.request.request.url == "https://example.com/file-a"
    await sql_manager.schedule_retry(dequeued.request_id, 60.0, 60.0, "boom")

    assert [
        dequeued.request.request.url
        for _ in range(6)
        if (dequeued := await queue.get_next_request()) is not None
    ] == [
        "https://example.com/file-b",
        "https://example.com/search",
        "https://example.com/page-b",
        "https://example.com/page-a",
        "https://example.com/s3",
    ]
