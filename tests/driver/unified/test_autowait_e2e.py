"""Autowait against a real browser: a step that fails on a selector waits for it.

A ``@step(auto_await_timeout=...)`` whose query misses on the first DOM
snapshot has the executor wait for that selector on the live page, re-snapshot,
and run the step again. The served page adds its late content only once the
server releases it, and the test releases it from inside the step's first
run, so the first snapshot never contains it, however slow the machine.

Skipped cleanly when no browser engine can launch (via the shared
``require_browser`` fixture in ``conftest``).
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from aiohttp import web

from jkent.common.decorators import entry, step
from jkent.data_types import (
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    ParsedData,
    Request,
    Selector,
)
from jkent.driver.database_engine.enums import RequestStatus
from jkent.driver.unified_driver import ScrapeRun
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
)
from jkent.driver.unified_driver.wiring import RunConfig
from tests.run_db_counts import run_counts, run_db
from tests.servers import StartedServer, start_app

if TYPE_CHECKING:
    from jkent.common.page_element import PageElement

#: Polls ``/release`` until the server answers 200, then calls ``add()``.
_RELEASE_JS = """
document.addEventListener("DOMContentLoaded", async function poll() {
  const response = await fetch("/release");
  if (response.status === 200) add(); else setTimeout(poll, 50);
});
"""

_LATE_HTML = f"""<html><body><script>
function add() {{
  const h = document.createElement("h1");
  h.id = "late";
  h.textContent = "arrived";
  document.body.appendChild(h);
}}
{_RELEASE_JS}</script></body></html>"""

_NEVER_HTML = "<html><body><p>no heading here</p></body></html>"

#: One row at load, the other two on release: a query for three already
#: matches something, so a plain wait for the selector returns at once.
_PARTIAL_HTML = f"""<html><body><ul><li>1</li></ul><script>
function add() {{
  for (const n of ["2", "3"]) {{
    const li = document.createElement("li");
    li.textContent = n;
    document.querySelector("ul").appendChild(li);
  }}
}}
{_RELEASE_JS}</script></body></html>"""

#: (selector, min_count, max_count) the step queries.
_HEADING = ("//h1[@id='late']", 1, 1)
_THREE_ROWS = ("//li", 3, None)


def _scraper(
    auto_await_timeout: int | None,
    query: tuple[str, int, int | None],
    release: threading.Event,
    runs: list[None],
) -> BaseScraper[dict[str, Any]]:
    """A one-page scraper whose step counts its runs and releases the page.

    The step's snapshot is already taken when the step runs, so releasing the
    late content from inside it cannot put that content in this snapshot.
    """
    xpath, min_count, max_count = query

    class _Scraper(BaseScraper[dict[str, Any]]):
        base = "http://127.0.0.1"

        @entry(dict)
        def start(self) -> Generator[Request, None, None]:
            yield Request(
                request=HTTPRequestParams(
                    method=HttpMethod.GET, url=f"{self.base}/page"
                ),
                step="parse_page",
            )

        @step(auto_await_timeout=auto_await_timeout)
        def parse_page(
            self, page: PageElement
        ) -> Generator[ParsedData[dict[str, Any]], None, None]:
            runs.append(None)
            release.set()
            found = page.query(
                Selector.XPath(xpath), "late content", min_count, max_count
            )
            yield ParsedData(data={"found": len(found)})

    return _Scraper()


async def _start_server(html: str, release: threading.Event) -> StartedServer:
    async def handler(_request: web.Request) -> web.Response:
        return web.Response(status=200, body=html, content_type="text/html")

    async def release_handler(_request: web.Request) -> web.Response:
        return web.Response(status=200 if release.is_set() else 204)

    app = web.Application()
    app.router.add_get("/page", handler)
    app.router.add_get("/release", release_handler)
    return await start_app(app)


def _outcome(db_path: Path) -> tuple[int, int]:
    """(results rows, the request's status code) after the run."""
    with run_db(db_path) as conn:
        (status,) = conn.execute("SELECT status FROM requests").fetchone()
    return run_counts(db_path)["results"], status


@pytest.mark.parametrize(
    ("html", "query", "auto_await_timeout", "results", "status", "step_runs"),
    [
        pytest.param(
            _LATE_HTML,
            _HEADING,
            10_000,
            1,
            RequestStatus.COMPLETED,
            2,
            id="waits",
        ),
        pytest.param(
            _LATE_HTML,
            _HEADING,
            None,
            0,
            RequestStatus.FAILED,
            1,
            id="no-autowait",
        ),
        pytest.param(
            _NEVER_HTML,
            _HEADING,
            300,
            0,
            RequestStatus.FAILED,
            1,
            id="times-out",
        ),
        pytest.param(
            _PARTIAL_HTML,
            _THREE_ROWS,
            10_000,
            1,
            RequestStatus.COMPLETED,
            2,
            id="waits-for-the-rest",
        ),
    ],
)
async def test_autowait_against_a_live_page(
    require_browser: None,
    tmp_path: Path,
    html: str,
    query: tuple[str, int, int | None],
    auto_await_timeout: int | None,
    results: int,
    status: RequestStatus,
    step_runs: int,
) -> None:
    release = threading.Event()
    runs: list[None] = []
    server = await _start_server(html, release)
    try:
        db_path = tmp_path / "run.db"
        scraper = _scraper(auto_await_timeout, query, release, runs)
        scraper.base = server.base_url  # type: ignore[attr-defined]
        # No db= here: the transport adopts the run's manager, the one
        # handle every writer to the run database must share.
        transport = PlaywrightTransport(scraper, headless=True)
        run = ScrapeRun(
            scraper,
            db_path,
            transport=transport,
            config=RunConfig(num_workers=1, rate_limited=False),
        )
        await run.open()
        try:
            await run.run()
        finally:
            await run.aclose()

        assert _outcome(db_path) == (results, status.code)
        # An autowait success is the step's second run, on a fresh snapshot.
        assert len(runs) == step_runs
    finally:
        await server.aclose()
