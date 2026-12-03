"""Sub-requests a page answers after the resolve stored its incidentals.

The Playwright transport stores a navigation's incidental captures once, at
the end of the resolve, and leaves a flush on the handle
(``WorkerHandle.flush_captures``) that stores them again with whatever the
page has fetched since; the worker hands it to the step executor, whose
autowait calls it on each fresh snapshot. These tests drive a real Chromium
page whose XHR the server holds until the test (or the step's first,
failing attempt) releases it, so the XHR is answered after that first store
by construction, not by timing.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
import sqlalchemy as sa
from aiohttp import web

from jkent.data_types import (
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    Request,
    Response,
    ScraperYield,
    Singular,
)
from jkent.driver.database_engine.compression import decompress
from jkent.driver.unified_driver.persistence import RequestQueue
from jkent.driver.unified_driver.transport import QueuedRequest
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
)
from tests.db_queries import fetch_requests
from tests.driver.unified.limiter_spies import TrackingRateLimiter
from tests.driver.unified.test_playwright_transport import (
    _pool_worker,
    _RecordingQueue,
    _RecordingStorage,
)
from tests.driver.unified.test_steps import (
    FakeScraper,
    _attach_step_metadata,
    _make_executor,
    _structural_exc,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Awaitable,
        Callable,
        Generator,
    )

    from playwright.async_api import Page

    from jkent.driver.database_engine.sql_manager import SQLManager
    from tests.servers import RouteHandler

    ServeRoutes = Callable[[dict[str, RouteHandler]], Awaitable[str]]


class _Scraper(BaseScraper[None]):
    """Minimal scraper: the transport only needs one to classify with."""


class _LateSite:
    """Pages whose one XHR the server answers only once released.

    ``/page/<who>`` fetches ``/late/<who>`` on DOMContentLoaded and, once
    it has read the body, appends ``#done-<who>`` holding it. The server
    holds ``/late/<who>`` until :meth:`release` is called for ``who``.
    """

    def __init__(self) -> None:
        self.base_url = ""
        self._release: defaultdict[str, asyncio.Event] = defaultdict(
            asyncio.Event
        )

    def release(self, who: str) -> None:
        """Let the server answer ``/late/<who>``."""
        self._release[who].set()

    def page_url(self, who: str) -> str:
        return f"{self.base_url}/page/{who}"

    def late_url(self, who: str) -> str:
        return f"{self.base_url}/late/{who}"

    @staticmethod
    def late_body(who: str) -> bytes:
        return f'{{"who": "{who}"}}'.encode()

    async def page(self, request: web.Request) -> web.Response:
        who = request.match_info["who"]
        html = (
            "<html><body><p>listing</p><script>"
            "document.addEventListener('DOMContentLoaded', () => {"
            f"fetch('/late/{who}').then(r => r.text()).then(t => {{"
            "const d = document.createElement('div');"
            f"d.id = 'done-{who}'; d.textContent = t;"
            "document.body.appendChild(d);"
            "});"
            "});"
            "</script></body></html>"
        )
        return web.Response(body=html, content_type="text/html")

    async def late(self, request: web.Request) -> web.Response:
        who = request.match_info["who"]
        await self._release[who].wait()
        return web.Response(
            body=self.late_body(who), content_type="application/json"
        )


@pytest.fixture
async def site(serve_routes: ServeRoutes) -> AsyncIterator[_LateSite]:
    late_site = _LateSite()
    late_site.base_url = await serve_routes(
        {"/page/{who}": late_site.page, "/late/{who}": late_site.late}
    )
    yield late_site
    # A test that failed before releasing an XHR would otherwise hold the
    # server's shutdown on it.
    for event in late_site._release.values():
        event.set()


@pytest.fixture
async def transport(
    require_browser: None, sql_manager: SQLManager
) -> AsyncIterator[PlaywrightTransport]:
    subject = PlaywrightTransport(_Scraper(), headless=True, db=sql_manager)
    await subject.open()
    try:
        yield subject
    finally:
        await subject.aclose()


async def _claimed_request(
    sql_manager: SQLManager, url: str
) -> tuple[int, Request]:
    """Insert a root request for ``url`` and claim it, as a worker would."""
    queue = RequestQueue(sql_manager)
    await queue.insert_root_request(
        Request(
            request=HTTPRequestParams(method=HttpMethod.GET, url=url),
            step="parse",
        )
    )
    dequeued = await queue.get_next_request()
    assert dequeued is not None
    request_id, request, _, _ = dequeued
    assert isinstance(request, Request)
    return request_id, request


async def _incidental_rows(
    sql_manager: SQLManager,
) -> list[tuple[int, str, int | None, bytes | None]]:
    """Every stored capture: parent id, URL, status and response body."""
    async with sql_manager.session_factory() as session:
        rows = (
            await session.execute(
                sa.text(
                    "SELECT ir.parent_request_id, ir.url, ir.status_code, "
                    "s.content_compressed "
                    "FROM incidental_requests ir "
                    "LEFT JOIN incidental_request_storage s "
                    "ON s.id = ir.storage_id ORDER BY ir.id"
                )
            )
        ).all()
    return [
        (
            parent,
            url,
            status,
            decompress(body) if body is not None else None,
        )
        for parent, url, status, body in rows
    ]


async def test_flush_stores_an_xhr_answered_after_the_resolve(
    transport: PlaywrightTransport,
    sql_manager: SQLManager,
    site: _LateSite,
) -> None:
    """The flush adds the late XHR, body and all, and keeps the rest once."""
    handle = await transport.acquire(0)
    url = site.page_url("a")
    rid, request = await _claimed_request(sql_manager, url)
    await transport.resolve(
        handle, QueuedRequest(request=request, request_id=rid)
    )

    # The XHR is held, so the resolve's store has no answer for it.
    first = await _incidental_rows(sql_manager)
    assert [row[1] for row in first if row[2] is not None] == [url]

    site.release("a")
    await handle.page.wait_for_selector("#done-a", state="attached")
    assert handle.flush_captures is not None
    await handle.flush_captures()

    rows = await _incidental_rows(sql_manager)
    assert [(p, u, s) for p, u, s, _ in rows] == [
        (rid, url, 200),
        (rid, site.late_url("a"), 200),
    ]
    assert rows[1][3] == site.late_body("a")


async def test_flush_skips_the_write_when_nothing_changed(
    transport: PlaywrightTransport,
    sql_manager: SQLManager,
    site: _LateSite,
) -> None:
    """A flush after an unchanged page writes nothing."""
    site.release("b")
    handle = await transport.acquire(0)
    rid, request = await _claimed_request(sql_manager, site.page_url("b"))
    await transport.resolve(
        handle, QueuedRequest(request=request, request_id=rid)
    )
    await handle.page.wait_for_selector("#done-b", state="attached")
    assert handle.flush_captures is not None
    await handle.flush_captures()

    writes: list[int] = []
    original = sql_manager.replace_incidental_requests

    async def counting(parent_request_id: int, records: Any) -> list[int]:
        writes.append(parent_request_id)
        return await original(parent_request_id, records)

    sql_manager.replace_incidental_requests = counting  # type: ignore[method-assign]
    await handle.flush_captures()

    assert writes == []


async def test_the_next_request_disarms_the_flush(
    transport: PlaywrightTransport,
    sql_manager: SQLManager,
    site: _LateSite,
) -> None:
    """A reused page drops the flush, so it can't store under the old id."""
    site.release("c")
    handle = await transport.acquire(0)
    rid, request = await _claimed_request(sql_manager, site.page_url("c"))
    await transport.resolve(
        handle, QueuedRequest(request=request, request_id=rid)
    )
    assert handle.flush_captures is not None

    assert await transport.acquire(0) is handle
    assert handle.flush_captures is None


def _done_marker(who: str) -> str:
    """How a snapshot of the DOM shows ``#done-<who>`` (not the script)."""
    return f'id="done-{who}"'


def _late_step(
    site: _LateSite, who: str, attempts: list[Response]
) -> Callable[[Response], Generator[ScraperYield[Any], None, None]]:
    """A step that needs ``#done-<who>`` and promotes the XHR behind it.

    Its first attempt runs on the resolve's snapshot, taken while the
    server still holds the XHR; only then is the XHR released, so autowait
    must wait for it and the retry is the one that can promote it.
    """

    def step(response: Response) -> Generator[ScraperYield[Any], None, None]:
        attempts.append(response)
        if _done_marker(who) not in response.text:
            site.release(who)
            raise _structural_exc()
        yield Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET, url=site.late_url(who)
            ),
            step="parse",
            nonnavigating=True,
            incidental=Singular(url=f"*/late/{who}"),
        )

    return step


async def test_autowait_stores_and_promotes_an_xhr_answered_while_waiting(
    transport: PlaywrightTransport,
    sql_manager: SQLManager,
    site: _LateSite,
) -> None:
    """Two pages at once: each retry promotes its own late XHR.

    Each request's stored incidentals are its navigation and its own XHR,
    once each, with the XHR's body; neither page's XHR lands under the
    other request.
    """
    pages = ("a", "b")
    claimed = {
        who: await _claimed_request(sql_manager, site.page_url(who))
        for who in pages
    }
    attempts: dict[str, list[Response]] = {who: [] for who in pages}

    async def run(worker_id: int, who: str) -> None:
        handle = await transport.acquire(worker_id)
        rid, request = claimed[who]
        response = await transport.resolve(
            handle, QueuedRequest(request=request, request_id=rid)
        )
        scraper = FakeScraper(_late_step(site, who, attempts[who]))
        _attach_step_metadata(scraper, auto_await_timeout=10_000)
        await _make_executor(sql_manager, scraper).complete_request(
            rid,
            response,
            request,
            "parse",
            page=handle.page,
            flush_captures=handle.flush_captures,
        )

    await asyncio.gather(*(run(i, who) for i, who in enumerate(pages)))

    rows = await _incidental_rows(sql_manager)
    children = await fetch_requests(sql_manager, status="pending")
    for who in pages:
        rid = claimed[who][0]
        assert _done_marker(who) not in attempts[who][0].text
        assert len(attempts[who]) >= 2
        assert sorted((u, s) for p, u, s, _ in rows if p == rid) == [
            (site.late_url(who), 200),
            (site.page_url(who), 200),
        ]
        assert [b for p, u, _, b in rows if u == site.late_url(who)] == [
            site.late_body(who)
        ]
        (child,) = [c for c in children if c.url == site.late_url(who)]
        assert child.parent_request_id == rid
        assert child.content_compressed is not None
        assert decompress(child.content_compressed) == site.late_body(who)


@dataclass
class _FlushingExecutor:
    """Releases the XHR, waits for the page to show it, then flushes."""

    site: _LateSite
    who: str
    completed: list[int] = field(default_factory=list)

    async def complete_request(
        self,
        request_id: int,
        response: Response,
        request: Request,
        step_name: str,
        *,
        page: Page | None = None,
        flush_captures: Callable[[], Awaitable[None]] | None = None,
        **_: Any,
    ) -> None:
        assert page is not None
        assert flush_captures is not None
        self.site.release(self.who)
        await page.wait_for_selector(f"#done-{self.who}", state="attached")
        await flush_captures()
        self.completed.append(request_id)


async def test_the_worker_hands_the_step_the_handles_flush(
    transport: PlaywrightTransport,
    sql_manager: SQLManager,
    site: _LateSite,
) -> None:
    """The flush the worker passes stores under the request it resolved."""
    rid, request = await _claimed_request(sql_manager, site.page_url("w"))
    executor = _FlushingExecutor(site, "w")
    storage = _RecordingStorage()
    worker = _pool_worker(
        queue=_RecordingQueue(items=[(rid, request, None, False)]),
        transport=transport,
        rate_limiter=TrackingRateLimiter(),
        executor=executor,
        storage=storage,
    )

    await worker.run()

    assert storage.failed == []
    assert executor.completed == [rid]
    rows = await _incidental_rows(sql_manager)
    assert [(p, u, s) for p, u, s, _ in rows] == [
        (rid, site.page_url("w"), 200),
        (rid, site.late_url("w"), 200),
    ]
