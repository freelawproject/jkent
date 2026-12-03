"""Sub-requests a page answers after the resolve stored its incidentals.

The Playwright transport stores a navigation's incidental captures once, at
the end of the resolve, and leaves a flush on the handle
(``WorkerHandle.flush_captures``) that stores them again with whatever the
page has fetched since. These tests drive a real Chromium page whose XHR the
server holds until the test (or the step) releases it, so the XHR is
answered after that first store by construction, not by timing.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import pytest
import sqlalchemy as sa
from aiohttp import web

from jkent.data_types import (
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    Request,
)
from jkent.driver.database_engine.compression import decompress
from jkent.driver.unified_driver.persistence import RequestQueue
from jkent.driver.unified_driver.transport import QueuedRequest
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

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
async def site(serve_routes: ServeRoutes) -> _LateSite:
    late_site = _LateSite()
    late_site.base_url = await serve_routes(
        {"/page/{who}": late_site.page, "/late/{who}": late_site.late}
    )
    return late_site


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
