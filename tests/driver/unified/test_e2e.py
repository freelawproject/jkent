"""End-to-end integration for the unified driver (A6 — Track A capstone).

Assembles a real ``ScrapeRun`` with the live ``HttpxTransport``, queue, storage,
workers, compactors, and rate limiter, and drives a small scrape
against the in-thread aiohttp test server (the ``server_url`` fixture). This is
the proof the units compose: unit + conformance passing never exercises the
real worker → transport → step → storage path, nor the run's wiring of
the per-step compactors and the rate-limit gate.

Asserted outcomes of a full run:
  - every request resolved and was marked completed, with no errors;
  - each ``ParsedData`` reached ``on_data`` and a ``results`` row;
  - the rate-limit gate was consulted once per request;
  - the per-step compactors recorded completions.

Graceful, resumable stop: a stop signalled before any work leaves the seeded
entry request pending (nothing completed), so the run can be resumed later.

Lanes: a run whose most urgent work sits in a reactive lane sends that lane
one request at a time while the rest of the pool serves the default lane,
and a probed default lane reports where it settled when the run closes.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Awaitable, Callable, Generator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from typing_extensions import override

from jkent.common.decorators import entry, step
from jkent.data_types import (
    DEFAULT_RATE_LIMIT,
    AdaptivePace,
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    ParsedData,
    ReactivePace,
    Request,
    Response,
)
from jkent.driver.database_engine.enums import RunStatus
from jkent.driver.unified_driver import PoolWorker, ScrapeRun
from jkent.driver.unified_driver.rate_limiter import RateLimiters
from jkent.driver.unified_driver.wiring import RunConfig
from tests.driver.unified.limiter_spies import TrackingRateLimiter
from tests.driver.unified.scrape_runs import completed_scrape
from tests.run_db_counts import run_counts

# --- A small decorated scraper -------------------------------------------


class _E2EScraper(BaseScraper[dict[str, Any]]):
    """entry → /test, then fan out N child pages, each yielding one datum."""

    base = "http://127.0.0.1"
    page_count = 5

    @entry(dict)
    def start(self) -> Generator[Request, None, None]:
        yield Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET, url=f"{self.base}/test"
            ),
            step="parse_entry",
        )

    @step
    def parse_entry(
        self, response: Response
    ) -> Generator[Request, None, None]:
        for i in range(1, self.page_count + 1):
            yield Request(
                request=HTTPRequestParams(
                    method=HttpMethod.GET, url=f"{self.base}/page{i}"
                ),
                step="parse_page",
                accumulated_data={"page": i},
            )

    @step
    def parse_page(
        self, response: Response
    ) -> Generator[ParsedData[dict[str, Any]], None, None]:
        yield ParsedData(
            data={"page": response.request.accumulated_data["page"]}
        )


def _make_scraper(server_url: str, *, page_count: int = 5) -> _E2EScraper:
    scraper = _E2EScraper()
    scraper.base = server_url
    scraper.page_count = page_count
    return scraper


# --- The capstone --------------------------------------------------------


async def test_end_to_end_scrape_composes(
    server_url: str, tmp_path: Path
) -> None:
    """A real scrape resolves, parses, persists, and wires every collaborator."""
    # Spy the gate through the worker seam. The run is unthrottled, so the
    # default lane it replaces is a ``NoopRateLimiter`` like the spy.
    gate = TrackingRateLimiter()

    class _GateSpyRun(ScrapeRun):
        @override
        def _make_worker(self, worker_id: int) -> PoolWorker:
            lanes = self.collaborators.rate_limiters
            return PoolWorker(
                worker_id,
                replace(
                    self.collaborators,
                    rate_limiters=RateLimiters(
                        {**lanes, DEFAULT_RATE_LIMIT: gate}
                    ),
                ),
            )

    db_path = tmp_path / "run.db"
    scraper = _make_scraper(server_url, page_count=5)
    async with completed_scrape(
        scraper,
        db_path,
        config=RunConfig(num_workers=2, rate_limited=False),
        run_type=_GateSpyRun,
    ) as (run, results):
        # Observable: every page's datum flowed to on_data.
        assert sorted(r["page"] for r in results) == [1, 2, 3, 4, 5]

        # The rate-limit gate was consulted once per request (entry + 5 pages).
        assert gate.gate_calls == 6

        # Compactors recorded completions for each step.
        entry_compactor = run.compactors.for_step("parse_entry")
        page_compactor = run.compactors.for_step("parse_page")
        assert entry_compactor is not None and entry_compactor.count == 1
        assert page_compactor is not None and page_compactor.count == 5

        # A drained, unstopped run reports done.
        assert await run.status() == "done"

    # Persisted: every request resolved + completed, 5 results, no errors.
    counts = run_counts(db_path)
    assert counts["completed"] == 6
    assert counts["with_response"] == 6
    assert counts["results"] == 5
    assert counts["errors"] == 0
    assert counts["pending"] == 0


async def test_graceful_stop_leaves_work_resumable(
    server_url: str, tmp_path: Path
) -> None:
    """A stop signalled before any work completes nothing and keeps it pending."""
    db_path = tmp_path / "run.db"
    scraper = _make_scraper(server_url, page_count=5)
    run = ScrapeRun(
        scraper,
        db_path,
        config=RunConfig(num_workers=2, rate_limited=False),
    )
    await run.open()
    run.stop()  # graceful shutdown requested before run()
    try:
        await run.run()
    finally:
        await run.aclose()

    # Nothing processed; the one seeded entry request is still pending, and
    # the run is stored as interrupted, so it is resumed rather than redone.
    counts = run_counts(db_path)
    assert counts["completed"] == 0
    assert counts["results"] == 0
    assert counts["pending"] == 1
    conn = sqlite3.connect(str(db_path))
    try:
        (status,) = conn.execute(
            "SELECT status FROM run_metadata WHERE id = 1"
        ).fetchone()
    finally:
        conn.close()
    assert RunStatus.from_code(status) is RunStatus.INTERRUPTED


# --- Lanes, end to end -----------------------------------------------------


class _LanedE2EScraper(BaseScraper[dict[str, Any]]):
    """An index fanning out to pages and, more urgently, to slow files."""

    rate_limits = AdaptivePace(seconds=0.005)
    named_rate_limits = {"files": ReactivePace(seconds=0)}

    base = "http://127.0.0.1"
    fan_out = 4

    @entry(dict)
    def start(self) -> Generator[Request, None, None]:
        yield Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET, url=f"{self.base}/index"
            ),
            step="parse_index",
        )

    @step
    def parse_index(
        self, response: Response
    ) -> Generator[Request, None, None]:
        for i in range(self.fan_out):
            yield Request(
                request=HTTPRequestParams(
                    method=HttpMethod.GET, url=f"{self.base}/file{i}"
                ),
                step="parse_file",
                priority=1,
            )
            yield Request(
                request=HTTPRequestParams(
                    method=HttpMethod.GET, url=f"{self.base}/page{i}"
                ),
                step="parse_page",
            )

    @step(rate_limit="files")
    def parse_file(
        self, response: Response
    ) -> Generator[ParsedData[dict[str, Any]], None, None]:
        yield ParsedData(data={"file": response.url})

    @step
    def parse_page(
        self, response: Response
    ) -> Generator[ParsedData[dict[str, Any]], None, None]:
        yield ParsedData(data={"page": response.url})


async def test_a_reactive_lane_runs_alongside_the_default_lane(
    serve_routes: Callable[
        [dict[str, Callable[[web.Request], Awaitable[web.Response]]]],
        Awaitable[str],
    ],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fan_out = _LanedE2EScraper.fan_out
    served: list[str] = []
    files_in_flight = 0
    most_files_in_flight = 0
    # A file is held open until every page has been served. Only a default
    # lane that does not wait on the files lane can get the pages through
    # while the first file is in flight, so the order below is forced, not
    # timed; the wait is bounded so a lane that does wait fails, not hangs.
    pages_served = asyncio.Event()
    file_waited_out = False
    pages_during_file = 0

    async def page(request: web.Request) -> web.Response:
        nonlocal pages_during_file
        served.append(request.path)
        if request.path.startswith("/page") and files_in_flight:
            pages_during_file += 1
        if sum(path.startswith("/page") for path in served) == fan_out:
            pages_served.set()
        return web.Response(text="<html></html>", content_type="text/html")

    async def file(request: web.Request) -> web.Response:
        nonlocal files_in_flight, most_files_in_flight, file_waited_out
        files_in_flight += 1
        most_files_in_flight = max(most_files_in_flight, files_in_flight)
        try:
            await asyncio.wait_for(pages_served.wait(), timeout=10)
        except TimeoutError:
            file_waited_out = True
            pages_served.set()  # let the rest of the run drain
        files_in_flight -= 1
        served.append(request.path)
        return web.Response(text="<html></html>", content_type="text/html")

    scraper = _LanedE2EScraper()
    scraper.base = await serve_routes(
        {
            "/index": page,
            **{f"/page{i}": page for i in range(fan_out)},
            **{f"/file{i}": file for i in range(fan_out)},
        }
    )

    db_path = tmp_path / "run.db"
    run = ScrapeRun(
        scraper,
        db_path,
        config=RunConfig(num_workers=4),
    )
    with caplog.at_level(logging.INFO, logger="jkent.driver.unified_driver"):
        await run.open()
        try:
            await run.run()
        finally:
            await run.aclose()

    counts = run_counts(db_path)
    assert counts["completed"] == 1 + 2 * fan_out
    assert counts["errors"] == 0
    assert counts["results"] == 2 * fan_out
    # The files are the most urgent work and each is held open, yet they
    # went one at a time and the pages did not queue up behind them.
    assert not file_waited_out, (
        f"the pages never got through while a file was in flight: {served}"
    )
    assert most_files_in_flight == 1
    assert pages_during_file >= 1, (
        f"no page was served while a file was in flight: {served}"
    )
    # The probed default lane said where it ended up.
    assert "Rate-limit probe on lane 'default'" in caplog.text
    assert "declared 1 request per 0.005s" in caplog.text
