"""Tests for ``PlaywrightTransport``.

Covers engine + page lifecycle (``open``/``aclose``, ``acquire``/
``release``), the navigation path (``resolve``: navigate, apply
``await_conditions``, snapshot the DOM, persist incidental sub-requests
against the request's row id, stage a forked tab from a parent's cached
response), crash recovery, and the shared ``Transport`` conformance suite.
Archive download is tested in ``test_playwright_archive.py``.

Browser-dependent tests are skipped cleanly when no browser engine can launch
(camoufox/chromium may be absent here); the structural-conformance checks run
without a browser. The navigation tests stand up a local aiohttp server and a
real in-memory DB.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import html
import json
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import pytest
import sqlalchemy as sa
from aiohttp import web
from playwright.async_api import (
    Error as PlaywrightError,
)
from playwright.async_api import (
    TimeoutError as PlaywrightTimeoutError,
)
from typing_extensions import override

from jkent.common.decorators import step
from jkent.common.exceptions import (
    PersistentHTTPResponseException,
    ScraperConfigError,
    TransientException,
    TransientKind,
)
from jkent.common.page_element import ViaFormSubmit, ViaLink
from jkent.common.via import FieldData
from jkent.data_types import (
    DEFAULT_RATE_LIMIT,
    NO_RATE_LIMIT,
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    ProxySetting,
    Request,
    Response,
    Selector,
    WaitForLoadState,
    WaitForSelector,
    WaitForTimeout,
    WaitForURL,
)
from jkent.driver.browser_engine.engines import (
    CamoufoxEngine,
    PlaywrightEngine,
)
from jkent.driver.browser_engine.worker_page import WorkerPage
from jkent.driver.database_engine.compression import compress
from jkent.driver.database_engine.database import init_database
from jkent.driver.database_engine.enums import RequestStatus
from jkent.driver.database_engine.sql_manager import (
    IncidentalCapture,
    SQLManager,
)
from jkent.driver.unified_driver.interstitials import (
    InterstitialHandler,
    WaitCondition,
)
from jkent.driver.unified_driver.persistence import RowOnlyErrorSink
from jkent.driver.unified_driver.rate_limiter import (
    CappedPaceLimiter,
    NoopRateLimiter,
    RateLimiters,
)
from jkent.driver.unified_driver.transport import (
    ArchiveStream,
    QueuedRequest,
    WorkerHandle,
)
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
    ResolveTimeout,
    _is_network_error,
    _origin_pattern,
)
from jkent.driver.unified_driver.wiring import RunCollaborators
from jkent.driver.unified_driver.worker import PoolWorker
from tests.db_staging import (
    insert_request_row as _insert_request_row,
)
from tests.db_staging import (
    insert_staged_parent as _insert_staged_parent,
)
from tests.driver.unified.conftest import (
    serve_archive_download,
)
from tests.driver.unified.limiter_spies import TrackingRateLimiter
from tests.driver.unified.test_async_lifecycle_conformance import (
    AsyncLifecycle,
    AsyncLifecycleConformance,
)
from tests.driver.unified.test_recoverable_conformance import (
    RecoverableConformance,
)
from tests.driver.unified.test_transport_conformance import (
    ClassificationConformance,
    TransportConformance,
)
from tests.servers import (
    StartedServer,
    self_signed_cert,
    single_page_app,
    start_app,
    status_app,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Awaitable,
        Callable,
        Generator,
        Sequence,
    )

    from playwright.async_api import BrowserContext, Page, Route
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from tests.servers import RouteHandler

    #: The ``serve_routes`` fixture: ``{path: handler}`` -> base URL.
    ServeRoutes = Callable[[dict[str, RouteHandler]], Awaitable[str]]


class _Scraper(BaseScraper[None]):
    """Minimal scraper (no CFCAP requirement -> standard playwright engine)."""

    @step
    def parse(self, response: Response) -> Generator[Request, None, None]:
        """No-op step so requests can reference ``step='parse'``.

        Worker tests drive a mocked step executor, but the worker still
        resolves this step's (empty) await_list before fetching, so it must be a
        discoverable step.
        """
        yield from ()


@pytest.fixture
async def transport(require_browser: None):
    subject = PlaywrightTransport(_Scraper(), headless=True)
    await subject.open()
    try:
        yield subject
    finally:
        await subject.aclose()


def _sql_manager(sf: async_sessionmaker[AsyncSession]) -> SQLManager:
    """Build an ``SQLManager`` over a test ``async_sessionmaker[AsyncSession]``.

    The parent-response read + incidental write touch only the session
    factory and lock; the engine is taken off the factory's bind.
    """
    engine = sf.kw["bind"]
    return SQLManager(engine, sf)


async def test_each_run_db_gets_its_own_browser_data_root(
    tmp_path: Path,
) -> None:
    """Two runs of one scraper never share a browser profile."""
    roots = []
    for name in ("a.db", "b.db"):
        engine, sf = await init_database(tmp_path / name)
        try:
            transport = PlaywrightTransport(
                _Scraper(), db=SQLManager(engine, sf)
            )
            roots.append(transport._build_engine()._user_data_root)
        finally:
            await engine.dispose()
    assert roots == [
        tmp_path / "a.db.browser-data",
        tmp_path / "b.db.browser-data",
    ]


# --- proxy ------------------------------------------------------------------


class _ProxiedScraper(_Scraper):
    proxy: ClassVar[str | ProxySetting | None] = "http://scraper-proxy:3128"


@pytest.mark.parametrize("browser_type", [None, "camoufox"])
@pytest.mark.parametrize(
    ("scraper", "proxy", "expected"),
    [
        (_Scraper(), None, ProxySetting.ENVIRONMENT),
        (_ProxiedScraper(), None, "http://scraper-proxy:3128"),
        (_ProxiedScraper(), ProxySetting.DIRECT, ProxySetting.DIRECT),
        (_ProxiedScraper(), "http://run-proxy:1", "http://run-proxy:1"),
    ],
    ids=["environment", "scraper", "run direct", "run url"],
)
def test_the_engine_gets_the_resolved_proxy(
    scraper: _Scraper,
    proxy: str | ProxySetting | None,
    expected: str | ProxySetting,
    browser_type: str | None,
) -> None:
    """The run's proxy, else the scraper's, else the environment — the
    rule the HTTP transport follows too."""
    engine = PlaywrightTransport(
        scraper, proxy=proxy, browser_type=browser_type
    )._build_engine()
    assert isinstance(engine, (PlaywrightEngine, CamoufoxEngine))
    assert engine._proxy == expected


def _proxy_app() -> tuple[web.Application, list[str]]:
    """A forward proxy that answers every request itself."""
    seen: list[str] = []

    async def proxy(request: web.Request) -> web.Response:
        seen.append(str(request.url))
        return web.Response(
            text="<html><body>via proxy</body></html>",
            content_type="text/html",
        )

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", proxy)
    return app, seen


async def check_scraper_proxy_carries_navigation(
    browser_type: str | None,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A browser scraper's declared proxy carries its navigation.

    The site's host does not resolve, so only the proxy can answer.
    """
    app, seen = _proxy_app()
    server = await start_app(app)

    class _Proxied(_Scraper):
        proxy: ClassVar[str | ProxySetting | None] = server.base_url

    transport = PlaywrightTransport(
        _Proxied(),
        headless=True,
        browser_type=browser_type,
        db=_sql_manager(memory_session_factory),
    )
    url = "http://scraper-site.test/page"
    try:
        await transport.open()
        handle = await transport.acquire(0)
        rid = await _insert_request_row(memory_session_factory, url)
        resp = await transport.resolve(
            handle, QueuedRequest(request=_request_for(url), request_id=rid)
        )
    finally:
        await transport.aclose()
        await server.runner.cleanup()
    assert "via proxy" in resp.text
    assert url in seen


async def test_scraper_proxy_carries_navigation(
    require_browser: None,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await check_scraper_proxy_carries_navigation(None, memory_session_factory)


@pytest.mark.camoufox
@pytest.mark.xdist_group("camoufox")
# Camoufox's advice to spoof geolocation to match a proxy's exit IP.
@pytest.mark.filterwarnings("ignore:When using a proxy")
async def test_scraper_proxy_carries_camoufox_navigation(
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await check_scraper_proxy_carries_navigation(
        "camoufox", memory_session_factory
    )


# --- local server --------------------------------------------------------


def _queued_for(url: str) -> QueuedRequest:
    """A minimal QueuedRequest — ``resolve`` reads its url to label failures."""
    return QueuedRequest(request=_request_for(url), request_id=1)


def _request_for(url: str) -> Request:
    return Request(
        request=HTTPRequestParams(method=HttpMethod.GET, url=url),
        step="parse",
    )


# --- Always-runnable structural conformance (no browser) ------------------


def test_exposes_full_transport_surface() -> None:
    """``PlaywrightTransport`` has the whole ``Transport`` method surface.

    Defined on the class itself, not inherited: ``Transport`` supplies
    defaults for several of these, and a missing override would silently fall
    back to them.
    """
    assert not PlaywrightTransport.__abstractmethods__
    for name in (
        "open",
        "aclose",
        "acquire",
        "release",
        "resolve",
        "resolve_archive",
        "finish_archiving",
    ):
        assert name in PlaywrightTransport.__dict__, name


async def test_export_cookies_none_without_context() -> None:
    """``export_cookies`` returns None before a context exists (no browser)."""
    subject = PlaywrightTransport(_Scraper())
    assert await subject.export_cookies() is None


async def test_cookie_round_trip_through_context(
    transport: PlaywrightTransport,
) -> None:
    """Cookies exported from the context re-import to the same cookie set."""
    context = transport._require_context()
    await context.add_cookies(
        [
            {
                "name": "sid",
                "value": "round-trip",
                "domain": "example.com",
                "path": "/",
            }
        ]
    )
    exported = await transport.export_cookies()
    assert exported is not None
    [cookie] = json.loads(exported)
    assert (cookie["name"], cookie["value"], cookie["domain"]) == (
        "sid",
        "round-trip",
        "example.com",
    )

    await context.clear_cookies()
    assert await transport.export_cookies() == "[]"
    await transport.import_cookies(exported)
    reexported = await transport.export_cookies()
    assert reexported is not None
    assert json.loads(reexported) == json.loads(exported)


async def test_resolve_without_db_raises() -> None:
    """``resolve`` needs a DB reference; without one it's a clear error."""
    subject = PlaywrightTransport(_Scraper())
    with pytest.raises(RuntimeError, match="DB reference"):
        await subject.resolve(None, None)  # type: ignore[arg-type]


async def test_acquire_before_open_raises() -> None:
    """Using the transport before ``open`` is a programming error."""
    subject = PlaywrightTransport(_Scraper())
    with pytest.raises(RuntimeError):
        await subject.acquire(0)


async def test_aclose_forgets_the_engine_even_when_teardown_raises() -> None:
    """A failing engine exit still leaves the transport closed, not half-open.

    Otherwise a second ``aclose`` re-exits a context manager that already
    ran, and ``acquire`` keeps handing out pages on a torn-down context.
    """

    class _FailingExit:
        def __init__(self) -> None:
            self.exits = 0

        async def __aenter__(self) -> BrowserContext:
            raise NotImplementedError  # the test only drives the exit

        async def __aexit__(self, *_exc: object) -> None:
            self.exits += 1
            raise RuntimeError("browser close failed")

    subject = PlaywrightTransport(_Scraper())
    cm = _FailingExit()
    subject._engine_cm = cm
    subject._engine = object()  # type: ignore[assignment]
    subject._context = object()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="browser close failed"):
        await subject.aclose()
    assert (subject._engine_cm, subject._engine, subject._context) == (
        None,
        None,
        None,
    )
    await subject.aclose()
    assert cm.exits == 1


# --- Browser-dependent lifecycle (skipped cleanly w/o a browser) ----------


async def test_open_then_aclose_clears_refs(require_browser: None) -> None:
    """``aclose`` releases everything ``open`` acquired (no leak)."""
    subject = PlaywrightTransport(_Scraper(), headless=True)
    await subject.open()
    assert subject._engine is not None
    assert subject._context is not None
    await subject.aclose()
    assert subject._engine is None
    # type-checkers keep the narrowing from the pre-close asserts; aclose() really does reset
    assert subject._engine_cm is None  # type: ignore[unreachable]
    assert subject._context is None
    assert subject._handles == {}


class TestPlaywrightTransportLifecycle(AsyncLifecycleConformance):
    """``PlaywrightTransport`` honors the open -> use -> aclose lifecycle."""

    @override
    @pytest.fixture
    async def subject(self, require_browser: None):
        # Yield + aclose in teardown: the base suite's
        # ``test_open_awaits_to_none`` opens without closing, which would leak
        # a live browser (and, for camoufox, deadlock the profile lock for the
        # next test). The teardown guarantees cleanup after every case.
        transport = PlaywrightTransport(_Scraper(), headless=True)
        try:
            yield transport
        finally:
            await transport.aclose()

    @override
    def live_resources(self, subject: AsyncLifecycle) -> int:
        """Engine, engine context-manager, context, and page handles."""
        assert isinstance(subject, PlaywrightTransport)
        return (
            (subject._engine is not None)
            + (subject._engine_cm is not None)
            + (subject._context is not None)
            + len(subject._handles)
        )


async def test_acquire_returns_worker_handle(
    transport: PlaywrightTransport,
) -> None:
    """``acquire`` yields a ``WorkerHandle`` with no-throw reset/close."""
    handle = await transport.acquire(0)
    assert isinstance(handle, WorkerHandle)
    await handle.reset_for_reuse()
    await handle.close()


async def test_acquire_stable_per_worker(
    transport: PlaywrightTransport,
) -> None:
    """Two acquires for the same worker id return the same handle."""
    first = await transport.acquire(1)
    second = await transport.acquire(1)
    assert first is second


async def test_release_then_acquire_is_fresh(
    transport: PlaywrightTransport,
) -> None:
    """After ``release`` the next ``acquire`` builds a fresh handle."""
    first = await transport.acquire(2)
    await transport.release(2)
    second = await transport.acquire(2)
    assert first is not second


async def test_release_unknown_worker_is_noop(
    transport: PlaywrightTransport,
) -> None:
    """Releasing a worker that never acquired is a no-op."""
    await transport.release(999)


# --- Navigation (skipped cleanly w/o a browser) ---------------------------


@pytest.fixture
async def nav_transport(
    require_browser: None,
    memory_session_factory: async_sessionmaker[AsyncSession],
):
    subject = PlaywrightTransport(
        _Scraper(),
        headless=True,
        db=_sql_manager(memory_session_factory),
    )
    await subject.open()
    try:
        yield subject
    finally:
        await subject.aclose()


async def test_resolve_returns_served_response(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """``resolve`` navigates and returns the served HTML, status, and URL."""
    html = "<html><body><h1 id='ok'>served</h1></body></html>"

    async def handler(_request: web.Request) -> web.Response:
        return web.Response(status=200, body=html, content_type="text/html")

    app = web.Application()
    app.router.add_get("/page", handler)
    server = await start_app(app)
    try:
        handle = await nav_transport.acquire(0)
        url = f"{server.base_url}/page"
        rid = await _insert_request_row(memory_session_factory, url)
        request = _request_for(url)
        queued = QueuedRequest(request=request, request_id=rid)
        resp = await nav_transport.resolve(handle, queued)

        assert resp.status_code == 200
        assert "served" in resp.text
        assert resp.url == url
        # The Response carries the exact request object it was given.
        assert resp.request is queued.request
    finally:
        await server.runner.cleanup()


def _closed_port_url() -> str:
    """A URL on a 127.0.0.1 port nothing listens on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/page"


async def resolve_refused(
    transport: PlaywrightTransport,
    session_factory: async_sessionmaker[AsyncSession],
) -> TransientException:
    """Resolve a URL nothing listens on; return the transient it raised."""
    url = _closed_port_url()
    handle = await transport.acquire(0)
    rid = await _insert_request_row(session_factory, url)
    with pytest.raises(TransientException) as excinfo:
        await transport.resolve(
            handle, QueuedRequest(request=_request_for(url), request_id=rid)
        )
    return excinfo.value


async def test_resolve_connection_refused_is_a_network_transient(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A navigation the network refuses is retried, as httpx retries it."""
    exc = await resolve_refused(nav_transport, memory_session_factory)
    assert exc.kind is TransientKind.NETWORK
    assert isinstance(exc.__cause__, PlaywrightError)


async def test_resolve_fails_a_self_signed_certificate_permanently(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    """A certificate the browser rejects is not retried: a retry meets the
    same certificate. The HTTP transport agrees on the same server
    (``test_httpx_classification``'s
    ``test_a_certificate_that_fails_verification_is_permanent``)."""
    server = await start_app(
        single_page_app("<html><body>ok</body></html>"),
        ssl_context=self_signed_cert(tmp_path),
    )
    try:
        url = f"{server.base_url}/page"
        handle = await nav_transport.acquire(0)
        rid = await _insert_request_row(memory_session_factory, url)
        # Chromium's net::ERR_CERT_*, Firefox's SEC_ERROR_* / SSL_ERROR_*.
        with pytest.raises(
            PlaywrightError, match=r"ERR_CERT_|SEC_ERROR_|SSL_ERROR_"
        ) as excinfo:
            await nav_transport.resolve(
                handle,
                QueuedRequest(request=_request_for(url), request_id=rid),
            )
    finally:
        await server.aclose()

    assert not isinstance(excinfo.value, TransientException)
    assert not _is_network_error(excinfo.value)


async def test_resolve_applies_await_conditions(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """``await_conditions`` are applied before snapshotting (load + selector).

    The ``.ready`` div is inserted by a timer after load, so a snapshot taken
    without waiting for the selector does not contain it.
    """
    html = (
        "<html><body><script>"
        "window.addEventListener('load', () => setTimeout(() => {"
        "const d = document.createElement('div');"
        "d.className = 'ready'; d.textContent = 'here';"
        "document.body.appendChild(d);"
        "}, 300));"
        "</script></body></html>"
    )

    async def handler(_request: web.Request) -> web.Response:
        return web.Response(status=200, body=html, content_type="text/html")

    app = web.Application()
    app.router.add_get("/page", handler)
    server = await start_app(app)
    try:
        handle = await nav_transport.acquire(0)
        url = f"{server.base_url}/page"
        rid = await _insert_request_row(memory_session_factory, url)
        request = _request_for(url)
        queued = QueuedRequest(request=request, request_id=rid)
        resp = await nav_transport.resolve(
            handle,
            queued,
            await_conditions=(
                WaitForLoadState(state="load", timeout=5000),
                WaitForSelector(selector=".ready", timeout=5000),
            ),
        )
        # The selector the await waited for is present in the snapshot.
        assert '<div class="ready">here</div>' in resp.text
        assert resp.status_code == 200
    finally:
        await server.runner.cleanup()


async def test_resolve_persists_incidentals(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A sub-request (fetch) is captured and persisted against request_id.

    ``/sub.json`` sends its headers at once and its body later, and the page
    marks the DOM as soon as ``fetch`` resolves (on headers). The resolve's
    await ends on that marker, so the body read is still in flight at
    snapshot time and lands in the row only if resolve drains the captures.
    """
    page_html = (
        "<html><body><script>"
        "fetch('/sub.json').then(r => {"
        "const d = document.createElement('div');"
        "d.id = 'fetched'; document.body.appendChild(d);"
        "return r.text();"
        "});"
        "</script></body></html>"
    )

    async def page_handler(_request: web.Request) -> web.Response:
        return web.Response(
            status=200, body=page_html, content_type="text/html"
        )

    async def sub_handler(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            status=200, headers={"content-type": "application/json"}
        )
        await response.prepare(request)
        await asyncio.sleep(0.5)
        await response.write(b'{"k": "v"}')
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_get("/page", page_handler)
    app.router.add_get("/sub.json", sub_handler)
    server = await start_app(app)
    try:
        handle = await nav_transport.acquire(0)
        url = f"{server.base_url}/page"
        rid = await _insert_request_row(memory_session_factory, url)
        request = _request_for(url)
        queued = QueuedRequest(request=request, request_id=rid)
        await nav_transport.resolve(
            handle,
            queued,
            await_conditions=(
                WaitForSelector(
                    selector="#fetched", state="attached", timeout=5000
                ),
            ),
        )

        sf = memory_session_factory
        async with sf() as session:
            rows = (
                await session.execute(
                    sa.text(
                        "SELECT ir.parent_request_id, ir.url, ir.status_code, "
                        "s.content_compressed IS NOT NULL "
                        "FROM incidental_requests ir "
                        "LEFT JOIN incidental_request_storage s "
                        "ON s.id = ir.storage_id"
                    )
                )
            ).all()
        # Exactly the navigation and its fetch, both tagged to the navigating
        # request id, both with the status and body stored (the body only
        # lands if resolve drained the capture tasks before persisting).
        assert sorted(tuple(row) for row in rows) == [
            (rid, url, 200, True),
            (rid, f"{server.base_url}/sub.json", 200, True),
        ]
    finally:
        await server.runner.cleanup()


async def test_resolve_stages_parent_then_via_navigates(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A via child stages the cached parent, then clicks through to the child.

    The cached parent body (served from the DB via route-intercept) carries a
    link to the real child; staging loads the parent, then via-navigation
    clicks the link and the snapshot is the *child* page.
    """

    async def child(_request: web.Request) -> web.Response:
        return web.Response(
            text="<html><body><h1 id='child'>child-page</h1></body></html>",
            content_type="text/html",
        )

    app = web.Application()
    app.router.add_get("/child", child)
    server = await start_app(app)
    try:
        child_url = f"{server.base_url}/child"
        staged_url = "https://staged.example/parent"
        staged_body = (
            f"<html><body><a id='go' href='{child_url}'>go</a></body></html>"
        ).encode()
        compressed = compress(staged_body)

        sf = memory_session_factory
        async with sf() as session:
            await session.execute(
                sa.text(
                    """
                    INSERT INTO requests (
                        status, priority, method, url,
                        step, current_location, response_status_code,
                        response_url, response_headers_json, content_compressed,
                        content_size_original, content_size_compressed,
                        compression_dict_id)
                    VALUES (:status, 9, :method, :url, 'parse', '', 200,
                        :url, NULL, :compressed, :osize, :csize, NULL)
                    """
                ),
                {
                    "status": RequestStatus.COMPLETED.code,
                    "method": HttpMethod.GET.code,
                    "url": staged_url,
                    "compressed": compressed,
                    "osize": len(staged_body),
                    "csize": len(compressed),
                },
            )
            await session.commit()
            parent_id = (
                await session.execute(
                    sa.text("SELECT id FROM requests WHERE url = :url"),
                    {"url": staged_url},
                )
            ).scalar_one()

        handle = await nav_transport.acquire(0)
        child_id = await _insert_request_row(sf, child_url)
        request = Request(
            request=HTTPRequestParams(method=HttpMethod.GET, url=child_url),
            step="parse",
            via=ViaLink(selector=Selector.CSS("#go"), description="to child"),
        )
        queued = QueuedRequest(
            request=request,
            request_id=child_id,
            parent_request_id=int(parent_id),
        )
        resp = await nav_transport.resolve(handle, queued)

        assert resp.url.endswith("/child")
        assert "child-page" in resp.text
        assert resp.request is queued.request
    finally:
        await server.runner.cleanup()


@dataclass
class _StagingSite:
    """A live site a staged parent's sub-requests and its child hit.

    ``hits`` counts what the *server* saw per path: the only proof a
    request was answered without reaching the network.
    """

    server: StartedServer
    hits: dict[str, int]

    @property
    def base(self) -> str:
        return self.server.base_url


#: The staged parent: a blocking script, an XHR still in flight when
#: staging returns (``/slow.json``), and the link to the child.
_STAGED_PARENT_HTML = (
    "<html><head><script src='/app.js'></script></head><body>"
    "<a id='go' href='/child'>go</a>"
    "<script>fetch('/slow.json');</script>"
    "</body></html>"
)

#: The child: one sub-request of its own, marked when it has answered.
_STAGED_CHILD_HTML = (
    "<html><body><h1>child-page</h1><script>"
    "fetch('/child.json').then(r => r.text()).then(() => {"
    "const d = document.createElement('div');"
    "d.id = 'fetched'; document.body.appendChild(d);"
    "});"
    "</script></body></html>"
)


@pytest.fixture
async def staging_site() -> AsyncIterator[_StagingSite]:
    hits: dict[str, int] = {}

    def counted(
        body: str, content_type: str, delay: float = 0.0
    ) -> Callable[[web.Request], Awaitable[web.Response]]:
        async def handler(request: web.Request) -> web.Response:
            hits[request.path] = hits.get(request.path, 0) + 1
            await asyncio.sleep(delay)
            return web.Response(body=body, content_type=content_type)

        return handler

    app = web.Application()
    for method in ("GET", "POST"):
        app.router.add_route(
            method, "/post.json", counted('{"posted":1}', "application/json")
        )
    app.router.add_get(
        "/app.js", counted("window.live = 1;", "text/javascript")
    )
    app.router.add_get("/data.json", counted('{"live":1}', "application/json"))
    app.router.add_get("/miss.json", counted('{"miss":1}', "application/json"))
    app.router.add_get(
        "/slow.json", counted('{"slow":1}', "application/json", delay=0.5)
    )
    app.router.add_get("/pic.png", counted("\x89PNG\r\n\x1a\n", "image/png"))
    app.router.add_get("/child", counted(_STAGED_CHILD_HTML, "text/html"))
    app.router.add_get(
        "/child.json", counted('{"child":1}', "application/json")
    )
    server = await start_app(app)
    try:
        yield _StagingSite(server=server, hits=hits)
    finally:
        await server.aclose()


async def _resolve_staged_child(
    transport: PlaywrightTransport,
    sf: async_sessionmaker[AsyncSession],
    site: _StagingSite,
    parent_id: int,
) -> list[str]:
    """Resolve ``/child`` via the staged parent; return its stored URLs."""
    child_url = f"{site.base}/child"
    child_id = await _insert_request_row(sf, child_url)
    handle = await transport.acquire(0)
    request = Request(
        request=HTTPRequestParams(method=HttpMethod.GET, url=child_url),
        step="parse",
        via=ViaLink(selector=Selector.CSS("#go"), description="to child"),
    )
    resp = await transport.resolve(
        handle,
        QueuedRequest(
            request=request, request_id=child_id, parent_request_id=parent_id
        ),
        await_conditions=(
            WaitForSelector(
                selector="#fetched", state="attached", timeout=5000
            ),
        ),
    )
    assert "child-page" in resp.text
    db = transport._db
    assert db is not None
    return [rec.url for rec in await db.get_incidental_requests(child_id)]


async def test_resolve_stores_no_staging_traffic_as_the_childs(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    staging_site: _StagingSite,
) -> None:
    """The child's incidentals are what its own navigation fetched.

    Staging re-serves the parent document and re-fires its sub-requests,
    one of them still in flight when staging returns; stored against the
    child, an ``incidental=`` promotion on it could match the parent's XHR.
    """
    sf = memory_session_factory
    base = staging_site.base
    parent_id = await _insert_staged_parent(
        sf, url=f"{base}/parent", body=_STAGED_PARENT_HTML.encode()
    )

    urls = await _resolve_staged_child(
        nav_transport, sf, staging_site, parent_id
    )

    assert staging_site.hits["/app.js"] == 1
    assert sorted(urls) == [f"{base}/child", f"{base}/child.json"]


#: A staged parent whose sub-requests the parent's own navigation stored.
#: Synchronous XHRs, so each one is answered before ``domcontentloaded``
#: and the page records what it was answered with.
_CACHED_PARENT_HTML = (
    "<html><head><script src='/app.js'></script></head><body>"
    "<a id='go' href='/child'>go</a><img src='/pic.png'>"
    "<script>"
    "function send(method, url, body) {"
    "  const x = new XMLHttpRequest(); x.open(method, url, false);"
    "  x.setRequestHeader('X-Token', 'fresh'); x.send(body);"
    "  return x.responseText;"
    "}"
    "const d = document.body.dataset;"
    "d.get = send('GET', '/data.json', null);"
    "d.post = send('POST', '/post.json', 'q=1');"
    "d.miss = send('GET', '/miss.json', null);"
    "</script></body></html>"
)


async def _store_parent_incidentals(
    transport: PlaywrightTransport, parent_id: int, base: str
) -> None:
    """Store the cached parent's sub-requests as its navigation captured them.

    Two POSTs to one URL, told apart by body; a ``/miss.json`` that failed,
    so has no body to serve; and a ``/child.json``, which the child's own
    navigation must still fetch live.
    """

    def capture(
        method: str,
        path: str,
        response: bytes | None,
        *,
        body: bytes | None = None,
        resource_type: str = "xhr",
    ) -> IncidentalCapture:
        rec = IncidentalCapture(
            resource_type=resource_type,
            method=method,
            url=f"{base}{path}",
            body=body,
        )
        if response is None:
            rec.failure_reason = "net::ERR_FAILED"
        else:
            rec.status_code = 200
            rec.response_headers_json = json.dumps(
                {"content-type": "text/plain", "content-encoding": "gzip"}
            )
            rec.set_body(response, compress(response))
        return rec

    db = transport._db
    assert db is not None
    await db.replace_incidental_requests(
        parent_id,
        [
            capture(
                "GET",
                "/app.js",
                b"document.documentElement.dataset.cached = '1';",
                resource_type="script",
            ),
            capture("GET", "/data.json", b"cached-get"),
            capture("POST", "/post.json", b"cached-other", body=b"q=0"),
            capture("POST", "/post.json", b"cached-post", body=b"q=1"),
            capture("GET", "/miss.json", None),
            capture("GET", "/child.json", b"cached-child"),
        ],
    )


async def check_staging_serves_sub_requests(
    transport: PlaywrightTransport,
    sf: async_sessionmaker[AsyncSession],
    site: _StagingSite,
) -> None:
    """What the parent's navigation stored answers its re-fired requests.

    Scripts and XHRs alike, GET or POST: a stored row with a body is served
    and the site never sees the request; anything else goes to the network,
    and blocked types stay blocked.
    """
    base = site.base
    parent_id = await _insert_staged_parent(
        sf, url=f"{base}/parent", body=_CACHED_PARENT_HTML.encode()
    )
    await _store_parent_incidentals(transport, parent_id, base)
    handle = await transport.acquire(0)

    await transport._stage_parent_tab(
        handle.page, parent_id, timeout_ms=10_000
    )

    page = handle.page
    # Read off the DOM: camoufox evaluates in an isolated world, which does
    # not see globals the page's own scripts set.
    assert (
        await page.evaluate("document.documentElement.dataset.cached") == "1"
    )
    assert await page.evaluate("document.body.dataset.get") == "cached-get"
    assert await page.evaluate("document.body.dataset.post") == "cached-post"
    assert await page.evaluate("document.body.dataset.miss") == '{"miss":1}'
    assert site.hits == {"/miss.json": 1}


async def check_served_staging_traffic_is_not_the_childs(
    transport: PlaywrightTransport,
    sf: async_sessionmaker[AsyncSession],
    site: _StagingSite,
) -> None:
    """Served responses fire ``response`` events too; none is the child's.

    And the serving ends with staging: the child's own sub-request is
    fetched live even though the parent stored a row for it.
    """
    base = site.base
    parent_id = await _insert_staged_parent(
        sf, url=f"{base}/parent", body=_CACHED_PARENT_HTML.encode()
    )
    await _store_parent_incidentals(transport, parent_id, base)

    urls = await _resolve_staged_child(transport, sf, site, parent_id)

    assert sorted(urls) == [f"{base}/child", f"{base}/child.json"]
    assert site.hits == {"/miss.json": 1, "/child": 1, "/child.json": 1}


async def test_stage_parent_tab_serves_sub_requests_from_stored_incidentals(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    staging_site: _StagingSite,
) -> None:
    await check_staging_serves_sub_requests(
        nav_transport, memory_session_factory, staging_site
    )


async def test_resolve_stores_no_served_staging_traffic_as_the_childs(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    staging_site: _StagingSite,
) -> None:
    await check_served_staging_traffic_is_not_the_childs(
        nav_transport, memory_session_factory, staging_site
    )


@pytest.mark.parametrize(
    ("bodies", "served"),
    [
        # The parent's load sends a nonce: every capture differs from the
        # replay, but they are all that one request.
        pytest.param([b'{"t":1}', b'{"t":1}'], b"first", id="one-request"),
        # Two different operations: the replay's is neither.
        pytest.param([b'{"op":"A"}', b'{"op":"B"}'], None, id="two-requests"),
    ],
)
async def test_unmatched_sub_request_body_is_served_only_when_unambiguous(
    memory_session_factory: async_sessionmaker[AsyncSession],
    bodies: list[bytes],
    served: bytes | None,
) -> None:
    """A body no capture sent gets a stored response only if all sent one.

    Captures that sent different bodies were different requests, and which
    of their responses belongs to a third is unknowable; the network
    answers it instead.
    """
    sf = memory_session_factory
    transport = PlaywrightTransport(_Scraper(), db=_sql_manager(sf))
    url = "https://x.example/graphql"
    parent_id = await _insert_request_row(sf, "https://x.example/parent")
    captures = []
    for sent, response in zip(bodies, (b"first", b"second"), strict=True):
        capture = IncidentalCapture(
            resource_type="fetch", method="POST", url=url, body=sent
        )
        capture.status_code = 200
        capture.response_headers_json = "{}"
        capture.set_body(response, compress(response))
        captures.append(capture)
    db = transport._db
    assert db is not None
    await db.replace_incidental_requests(parent_id, captures)

    lookup = await transport._parent_sub_requests(parent_id)
    cached = await lookup("POST", url, b'{"op":"C","t":2}')

    assert (cached.body if cached is not None else None) == served
    # A body a capture did send still gets that capture's response.
    lookup = await transport._parent_sub_requests(parent_id)
    exact = await lookup("POST", url, bodies[1])
    assert exact is not None
    assert exact.body == (b"first" if bodies[0] == bodies[1] else b"second")


async def test_repeated_sub_request_replays_captures_in_order(
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A request the parent made twice gets each stored answer in turn.

    A page that polls (first "loading", then the content) must replay to
    the content; once the captures run out, the network answers, as for
    any request the parent's navigation did not store.
    """
    sf = memory_session_factory
    transport = PlaywrightTransport(_Scraper(), db=_sql_manager(sf))
    url = "https://x.example/status.json"
    parent_id = await _insert_request_row(sf, "https://x.example/parent")
    captures = []
    for response in (b"loading", b"<a href='/target'>ready</a>"):
        capture = IncidentalCapture(
            resource_type="fetch", method="GET", url=url
        )
        capture.status_code = 200
        capture.response_headers_json = "{}"
        capture.set_body(response, compress(response))
        captures.append(capture)
    db = transport._db
    assert db is not None
    await db.replace_incidental_requests(parent_id, captures)

    lookup = await transport._parent_sub_requests(parent_id)
    first = await lookup("GET", url, None)
    second = await lookup("GET", url, None)

    assert first is not None and first.body == b"loading"
    assert second is not None and second.body == b"<a href='/target'>ready</a>"
    assert await lookup("GET", url, None) is None


async def test_resolve_no_via_child_navigates_to_own_url(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A child with a parent only for lineage (no via) goes to its OWN url.

    Regression guard: staging must NOT fire for a no-via child, even with a
    parent_request_id — it would otherwise snapshot the parent (the fixed bug).
    """

    async def own(_request: web.Request) -> web.Response:
        return web.Response(
            text="<html><body id='own'>own-page</body></html>",
            content_type="text/html",
        )

    app = web.Application()
    app.router.add_get("/own", own)
    server = await start_app(app)
    try:
        sf = memory_session_factory
        # A parent row exists but is never staged (the child has no via).
        parent_id = await _insert_request_row(
            sf, "https://staged.example/parent"
        )
        child_url = f"{server.base_url}/own"
        child_id = await _insert_request_row(sf, child_url)

        handle = await nav_transport.acquire(0)
        queued = QueuedRequest(
            request=_request_for(child_url),
            request_id=child_id,
            parent_request_id=parent_id,
        )
        resp = await nav_transport.resolve(handle, queued)

        assert resp.url.endswith("/own")
        assert "own-page" in resp.text
    finally:
        await server.runner.cleanup()


async def test_resolve_via_child_of_unstored_parent_navigates_to_own_url(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A via child whose parent has no stored response goes to its own url."""

    async def own(_request: web.Request) -> web.Response:
        return web.Response(
            text="<html><body id='own'>own-page</body></html>",
            content_type="text/html",
        )

    base = await serve_routes({"/own": own})
    sf = memory_session_factory
    parent_id = await _insert_request_row(sf, "https://staged.example/parent")
    child_url = f"{base}/own"
    child_id = await _insert_request_row(sf, child_url)

    handle = await nav_transport.acquire(0)
    request = Request(
        request=HTTPRequestParams(method=HttpMethod.GET, url=child_url),
        step="parse",
        via=ViaLink(selector=Selector.CSS("#go"), description="to child"),
    )
    queued = QueuedRequest(
        request=request, request_id=child_id, parent_request_id=parent_id
    )
    resp = await nav_transport.resolve(handle, queued)

    assert resp.url == child_url
    assert "own-page" in resp.text


@pytest.fixture
async def counted_search() -> AsyncIterator[_StagingSite]:
    """A ``/search`` that answers any method 200 and counts what reached it."""
    hits: dict[str, int] = {}

    async def search(request: web.Request) -> web.Response:
        key = f"{request.method} {request.path}"
        hits[key] = hits.get(key, 0) + 1
        return web.Response(
            text="<html><body>search-form</body></html>",
            content_type="text/html",
        )

    app = web.Application()
    app.router.add_route("*", "/search", search)
    server = await start_app(app)
    try:
        yield _StagingSite(server=server, hits=hits)
    finally:
        await server.aclose()


#: Requests a bare ``goto`` cannot send: it would issue a body-less GET.
_BODIED_PARAMS = [
    pytest.param(HttpMethod.POST, {"q": "x"}, None, id="post-data"),
    pytest.param(HttpMethod.POST, None, None, id="post-no-body"),
    pytest.param(HttpMethod.GET, None, {"q": "x"}, id="get-json"),
    # An empty JSON value is still a body: httpx sends it.
    pytest.param(HttpMethod.GET, None, {}, id="get-empty-json-object"),
    pytest.param(HttpMethod.GET, None, [], id="get-empty-json-array"),
    pytest.param(HttpMethod.GET, None, 0, id="get-json-zero"),
]


@pytest.mark.parametrize(("method", "data", "json_body"), _BODIED_PARAMS)
async def test_resolve_rejects_a_via_less_request_that_is_not_a_plain_get(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    counted_search: _StagingSite,
    method: HttpMethod,
    data: dict[str, str] | None,
    json_body: object,
) -> None:
    """With no via the browser can only navigate, so it sends nothing.

    A ``goto`` would send a GET and the page it got back would be stored as
    the request's answer; the archive path refuses the same request.
    """
    url = f"{counted_search.base}/search"
    rid = await _insert_request_row(memory_session_factory, url)
    request = Request(
        request=HTTPRequestParams(
            method=method, url=url, data=data, json=json_body
        ),
        step="parse",
    )
    handle = await nav_transport.acquire(0)

    with pytest.raises(ScraperConfigError, match="has no via"):
        await nav_transport.resolve(
            handle, QueuedRequest(request=request, request_id=rid)
        )

    assert counted_search.hits == {}


async def test_resolve_rejects_a_parentless_via_request_that_is_not_a_plain_get(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    counted_search: _StagingSite,
) -> None:
    """A via with no parent page has nothing to submit from, so it sends nothing.

    Only a root request with a hand-built via reaches this; a ``goto`` would
    send the POST as a GET.
    """
    url = f"{counted_search.base}/search"
    rid = await _insert_request_row(memory_session_factory, url)
    request = Request(
        request=HTTPRequestParams(
            method=HttpMethod.POST, url=url, data={"q": "x"}
        ),
        step="parse",
        via=ViaFormSubmit(
            form_selector=Selector.CSS("#f"),
            submit_selector=None,
            field_data=[("q", "x")],
            description="search form",
        ),
    )
    handle = await nav_transport.acquire(0)

    with pytest.raises(ScraperConfigError, match="no parent page"):
        await nav_transport.resolve(
            handle, QueuedRequest(request=request, request_id=rid)
        )

    assert counted_search.hits == {}


async def test_resolve_bodied_via_child_of_unstored_parent_is_transient(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    counted_search: _StagingSite,
) -> None:
    """A POST form whose parent has nothing to stage is retried, not GET.

    Only the staged parent's form can send the body; navigating to the
    action instead would store the GET's page as the submission's answer.
    """
    sf = memory_session_factory
    parent_id = await _insert_request_row(sf, "https://staged.example/parent")
    url = f"{counted_search.base}/search"
    child_id = await _insert_request_row(sf, url)
    request = Request(
        request=HTTPRequestParams(
            method=HttpMethod.POST, url=url, data={"q": "x"}
        ),
        step="parse",
        via=ViaFormSubmit(
            form_selector=Selector.CSS("#f"),
            submit_selector=None,
            field_data=[("q", "x")],
            description="search form",
        ),
    )
    handle = await nav_transport.acquire(0)

    with pytest.raises(TransientException) as excinfo:
        await nav_transport.resolve(
            handle,
            QueuedRequest(
                request=request,
                request_id=child_id,
                parent_request_id=parent_id,
            ),
        )

    assert "parent has no stored response to stage" in str(excinfo.value)
    assert counted_search.hits == {}
    db = nav_transport._db
    assert db is not None
    assert await db.get_stored_response(child_id) is None


#: Enough similar pages for zstd to train a dictionary on.
_DICT_CORPUS = [
    (
        "<html><head><title>Opinion {n}</title></head><body>"
        "<div class='case-header'><h1>Case Number: {n}</h1></div>"
        "<div class='opinion'><p>The court finds that the defendant in "
        "matter {n} is liable for damages. The plaintiff's motion for "
        "summary judgment is granted.</p></div></body></html>"
    )
    .replace("{n}", str(n))
    .encode()
    for n in range(20)
]


async def test_stage_parent_tab_serves_dictionary_compressed_body(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A parent recompressed onto a trained dictionary stages its real body."""
    sf = memory_session_factory
    ids = [
        await _insert_staged_parent(
            sf, url=f"https://staged.example/p/{n}", body=body
        )
        for n, body in enumerate(_DICT_CORPUS)
    ]
    db = nav_transport._db
    assert db is not None
    dict_id = await db.train_compression_dict(
        "parse", sample_limit=len(ids), dict_size=4096
    )
    await db.recompress_responses("parse", dict_id=dict_id)
    parent = await db.get_stored_response(ids[7])
    assert parent is not None
    assert parent.compression_dict_id == dict_id

    handle = await nav_transport.acquire(0)
    staged = await nav_transport._stage_parent_tab(
        handle.page, ids[7], timeout_ms=10_000
    )

    assert staged is True
    assert handle.page.url == "https://staged.example/p/7"
    assert "Case Number: 7" in await handle.page.content()


async def test_stage_parent_tab_names_a_missing_dictionary(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent whose dictionary is gone fails as the shared helper says.

    Not as a raw zstd error from decompressing without it.
    """
    sf = memory_session_factory
    ids = [
        await _insert_staged_parent(
            sf, url=f"https://staged.example/p/{n}", body=body
        )
        for n, body in enumerate(_DICT_CORPUS)
    ]
    db = nav_transport._db
    assert db is not None
    dict_id = await db.train_compression_dict(
        "parse", sample_limit=len(ids), dict_size=4096
    )
    await db.recompress_responses("parse", dict_id=dict_id)

    async def _gone(_dict_id: int) -> None:
        return None

    monkeypatch.setattr(db, "get_dict_by_id", _gone)
    handle = await nav_transport.acquire(0)

    with pytest.raises(ValueError, match=f"Dictionary {dict_id} not found"):
        await nav_transport._stage_parent_tab(
            handle.page, ids[7], timeout_ms=10_000
        )


async def _set_stored_headers(
    sf: async_sessionmaker[AsyncSession], request_id: int, headers: str
) -> None:
    """Overwrite a stored response's headers JSON."""
    async with sf() as session:
        await session.execute(
            sa.text(
                "UPDATE requests SET response_headers_json = :headers "
                "WHERE id = :id"
            ),
            {"headers": headers, "id": request_id},
        )
        await session.commit()


async def test_stage_parent_tab_keeps_the_live_session_cookie(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A stored ``Set-Cookie`` is not replayed over the live cookie jar.

    The parent's cookie was the session at the time it was fetched; staging
    it again would roll the context back to that session.
    """
    sf = memory_session_factory
    url = "https://staged.example/cookie"
    parent_id = await _insert_staged_parent(
        sf, url=url, body=b"<html><body>parent</body></html>"
    )
    await _set_stored_headers(
        sf,
        parent_id,
        json.dumps({"Set-Cookie": "SESSIONID=stale; Path=/"}),
    )
    handle = await nav_transport.acquire(0)
    await handle.page.context.add_cookies(
        [{"name": "SESSIONID", "value": "live", "url": url}]
    )

    await nav_transport._stage_parent_tab(
        handle.page, parent_id, timeout_ms=10_000
    )

    (cookie,) = await handle.page.context.cookies(url)
    assert cookie["value"] == "live"


class _ClearingHandler(InterstitialHandler):
    """Detects ``#challenge``; clearing it adds ``#content`` after a delay."""

    def __init__(self) -> None:
        self.cleared = 0

    def waitlist(self) -> list[WaitCondition]:
        return [
            WaitForSelector("#challenge", state="attached", timeout=30_000)
        ]

    async def navigate_through(self, page: Page) -> None:
        self.cleared += 1
        await page.evaluate(
            """() => {
                document.body.innerHTML = '<p>cleared</p>';
                setTimeout(() => {
                    const d = document.createElement('div');
                    d.id = 'content';
                    d.textContent = 'real-content';
                    document.body.appendChild(d);
                }, 500);
            }"""
        )


async def test_resolve_interstitial_win_navigates_through_then_awaits(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A winning handler clears the page, then the scraper's awaits apply.

    The challenge's own 403 describes a document that is gone, so the
    response falls back to 200 instead of claiming it.
    """

    async def challenge(_request: web.Request) -> web.Response:
        return web.Response(
            status=403,
            text="<html><body><div id='challenge'>wait</div></body></html>",
            content_type="text/html",
        )

    base = await serve_routes({"/page": challenge})
    handler = _ClearingHandler()
    nav_transport._interstitial_handlers = [handler]
    url = f"{base}/page"
    rid = await _insert_request_row(memory_session_factory, url)

    handle = await nav_transport.acquire(0)
    resp = await nav_transport.resolve(
        handle,
        QueuedRequest(request=_request_for(url), request_id=rid),
        await_conditions=(WaitForSelector("#content", timeout=30_000),),
    )

    assert handler.cleared == 1
    assert "real-content" in resp.text
    assert "challenge" not in resp.text
    assert resp.status_code == 200


async def test_resolve_honours_wait_for_url(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A ``WaitForURL`` holds the snapshot until the page reaches the URL."""

    async def start(_request: web.Request) -> web.Response:
        return web.Response(
            text=(
                "<html><body><script>"
                "setTimeout(() => history.pushState({}, '', '/done'), 300);"
                "</script></body></html>"
            ),
            content_type="text/html",
        )

    base = await serve_routes({"/start": start})
    url = f"{base}/start"
    rid = await _insert_request_row(memory_session_factory, url)

    handle = await nav_transport.acquire(0)
    resp = await nav_transport.resolve(
        handle,
        QueuedRequest(request=_request_for(url), request_id=rid),
        await_conditions=(WaitForURL("**/done", timeout=5000),),
    )

    assert resp.url == f"{base}/done"


async def test_resolve_status_is_the_snapshotted_documents(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A page that script-redirects to a 404 fails as that 404.

    The status describes the document the snapshot was taken of, not the
    one the navigation first answered with.
    """

    async def start(_request: web.Request) -> web.Response:
        return web.Response(
            text=(
                "<html><body><script>"
                "setTimeout(() => { location.href = '/gone'; }, 100);"
                "</script></body></html>"
            ),
            content_type="text/html",
        )

    async def gone(_request: web.Request) -> web.Response:
        return web.Response(
            status=404,
            text="<html><body>not found</body></html>",
            content_type="text/html",
        )

    base = await serve_routes({"/start": start, "/gone": gone})
    url = f"{base}/start"
    rid = await _insert_request_row(memory_session_factory, url)

    handle = await nav_transport.acquire(0)
    with pytest.raises(PersistentHTTPResponseException) as excinfo:
        await nav_transport.resolve(
            handle,
            QueuedRequest(request=_request_for(url), request_id=rid),
            await_conditions=(WaitForURL("**/gone", timeout=5000),),
        )

    assert excinfo.value.status_code == 404
    assert excinfo.value.url == f"{base}/gone"


async def test_resolve_status_follows_a_script_redirect_off_an_error(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A 404 shell that script-redirects to real content succeeds."""

    async def shell(_request: web.Request) -> web.Response:
        return web.Response(
            status=404,
            text=(
                "<html><body><script>"
                "location.href = '/content';"
                "</script></body></html>"
            ),
            content_type="text/html",
        )

    async def content(_request: web.Request) -> web.Response:
        return web.Response(
            text="<html><body><div id='c'>real</div></body></html>",
            content_type="text/html",
        )

    base = await serve_routes({"/shell": shell, "/content": content})
    url = f"{base}/shell"
    rid = await _insert_request_row(memory_session_factory, url)

    handle = await nav_transport.acquire(0)
    resp = await nav_transport.resolve(
        handle,
        QueuedRequest(request=_request_for(url), request_id=rid),
        await_conditions=(WaitForSelector("#c", timeout=5000),),
    )

    assert resp.status_code == 200
    assert resp.url == f"{base}/content"


async def test_a_url_wait_does_not_outrace_an_interstitial() -> None:
    """A challenge served at the awaited URL is handled, not snapshotted.

    The URL wait and the handler's marker both pass at once against the
    challenge page; a URL proves nothing about the content, so the handler
    wins.
    """

    class _ChallengeAtUrl:
        async def wait_for_url(self, _url: str, **_kwargs: object) -> None:
            return None

        async def wait_for_selector(
            self, _selector: str, **_kwargs: object
        ) -> None:
            return None

    class _Handler(InterstitialHandler):
        def waitlist(self) -> list[WaitCondition]:
            return [WaitForSelector("#challenge", state="attached")]

        async def navigate_through(self, page: Page) -> None:
            return None

    handler = _Handler()
    t = PlaywrightTransport(_Scraper())
    t._interstitial_handlers = [handler]

    winner = await t._race_await_lists(
        _ChallengeAtUrl(),  # type: ignore[arg-type]
        [WaitForURL("**/case/*")],
        timeout_ms=1000,
    )

    assert winner is handler


async def test_resolve_honours_wait_for_timeout(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A ``WaitForTimeout`` delays the snapshot by at least its timeout."""

    async def page(_request: web.Request) -> web.Response:
        return web.Response(
            text="<html><body>page</body></html>", content_type="text/html"
        )

    base = await serve_routes({"/page": page})
    url = f"{base}/page"
    rid = await _insert_request_row(memory_session_factory, url)

    handle = await nav_transport.acquire(0)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await nav_transport.resolve(
        handle,
        QueuedRequest(request=_request_for(url), request_id=rid),
        await_conditions=(WaitForTimeout(400),),
    )

    assert loop.time() - started >= 0.4


# --- ViaFormSubmit navigation --------------------------------------------


# --- ViaFormSubmit ---------------------------------------------------------
#
# What the browser actually submits when a ``ViaFormSubmit`` child fills a
# staged form. The cross-transport version of this contract — generated forms
# driven through every transport against a vanilla-browser oracle — lives in
# tests/form_conformance/; what these pin is the Playwright *fill* path
# specifically: that it reaches the rendered controls, unchecks and deselects
# what an override dropped, and injects what the form never rendered.


async def _submit_staged_form(
    transport: PlaywrightTransport,
    sf: async_sessionmaker[AsyncSession],
    *,
    controls: str,
    field_data: FieldData,
    submit_selector: str | None = "#go",
) -> tuple[list[tuple[str, str]], Response]:
    """Fill and submit one staged form; return its submitted query + response.

    The form is staged from cache (so no network fetches it), ``controls`` are
    its fields, and the GET action lands on an echo server that reports every
    query pair it received, in order, repeats included.
    """

    async def results(request: web.Request) -> web.Response:
        pairs = [(k, v) for k, v in request.query.items() if k != "go"]
        return web.Response(
            text=f"<html><body><pre id='q'>{pairs!r}</pre></body></html>",
            content_type="text/html",
        )

    app = web.Application()
    app.router.add_get("/results", results)
    server = await start_app(app)
    try:
        submit = (
            "<button type='submit' id='go'>Search</button>"
            if submit_selector == "#go"
            else ""
        )
        form_body = (
            "<html><body>"
            f"<form id='f' method='get' action='{server.base_url}/results'>"
            f"{controls}{submit}"
            "</form></body></html>"
        ).encode()
        parent_id = await _insert_staged_parent(
            sf, url="https://staged.example/form", body=form_body
        )
        result_url = f"{server.base_url}/results"
        child_id = await _insert_request_row(sf, result_url)
        request = Request(
            request=HTTPRequestParams(method=HttpMethod.GET, url=result_url),
            step="parse",
            via=ViaFormSubmit(
                form_selector=Selector.CSS("#f"),
                submit_selector=submit_selector,
                field_data=field_data,
                description="form search",
            ),
        )
        handle = await transport.acquire(0)
        resp = await transport.resolve(
            handle,
            QueuedRequest(
                request=request,
                request_id=child_id,
                parent_request_id=parent_id,
            ),
        )
        return _echoed_pairs(resp), resp
    finally:
        await server.runner.cleanup()


def _echoed_pairs(resp: Response) -> list[tuple[str, str]]:
    """The query pairs the echo server reported, read back off the page."""
    match = re.search(r"<pre id=\"q\">(.*?)</pre>", resp.text, re.S)
    assert match is not None, f"no echo block in {resp.text!r}"
    return ast.literal_eval(html.unescape(match.group(1)))


@pytest.mark.parametrize(
    ("controls", "field_data", "expected"),
    [
        pytest.param(
            "<input type='text' name='case_type'>",
            [("case_type", "Property Dispute")],
            [("case_type", "Property Dispute")],
            id="text-field-typed",
        ),
        # Hidden and CSS-invisible inputs must be assigned, not skipped: a
        # viewstate token lives in one and is required by the server.
        pytest.param(
            "<input type='hidden' name='vs' value=''>"
            "<input name='iso' style='display:none' value=''>",
            [("vs", "viewstate-token"), ("iso", "2024-01-01")],
            [("vs", "viewstate-token"), ("iso", "2024-01-01")],
            id="hidden-and-invisible-assigned",
        ),
        pytest.param(
            "<input type='radio' name='c' value='civil'>"
            "<input type='radio' name='c' value='criminal' checked>",
            [("c", "civil")],
            [("c", "civil")],
            id="radio-switched",
        ),
        pytest.param(
            "<select name='c'>"
            "<option value='Contract'>Contract</option>"
            "<option value='Defamation' selected>Defamation</option>"
            "</select>",
            [("c", "Contract")],
            [("c", "Contract")],
            id="select-chosen",
        ),
        # Repeated keys: every matching box is checked and every matching
        # option selected, and they travel as repeated names as a browser
        # POSTs them — not as one repr of a list.
        pytest.param(
            "<input type='checkbox' name='c' value='civil'>"
            "<input type='checkbox' name='c' value='criminal'>"
            "<input type='checkbox' name='c' value='family'>",
            [("c", "civil"), ("c", "family")],
            [("c", "civil"), ("c", "family")],
            id="checkbox-group-repeated-keys",
        ),
        pytest.param(
            "<select name='c' multiple>"
            "<option value='Contract'>Contract</option>"
            "<option value='Defamation'>Defamation</option>"
            "<option value='Tort'>Tort</option>"
            "</select>",
            [("c", "Contract"), ("c", "Tort")],
            [("c", "Contract"), ("c", "Tort")],
            id="multi-select-repeated-keys",
        ),
        # An override is exactly what submits: the browser has to undo the
        # rendered state the override dropped, not add to it.
        pytest.param(
            "<input type='radio' name='c' value='civil'>"
            "<input type='radio' name='c' value='criminal' checked>",
            [("c", "family")],
            [("c", "family")],
            id="radio-value-matches-nothing",
        ),
        pytest.param(
            "<input type='checkbox' name='c' value='a' checked>"
            "<input type='checkbox' name='c' value='b'>",
            [("c", "b")],
            [("c", "b")],
            id="checkbox-scalar-replaces-rendered",
        ),
        pytest.param(
            "<input type='checkbox' name='c' value='a' checked>"
            "<input type='checkbox' name='c' value='b' checked>",
            [("c", [])],
            [],
            id="checkbox-group-emptied",
        ),
        pytest.param(
            "<input type='checkbox' name='c' value='a' checked>"
            "<input type='checkbox' name='c' value='b'>",
            [("c", "b"), ("c", "z")],
            [("c", "b"), ("c", "z")],
            id="checkbox-list-replaces-rendered",
        ),
        pytest.param(
            "<select name='c'><option value='a' selected>A</option></select>",
            [("c", "nope")],
            [("c", "nope")],
            id="select-value-matches-no-option",
        ),
        pytest.param(
            "<select name='c' multiple><option value='a'>A</option>"
            "<option value='b' selected>B</option></select>",
            [("c", "a"), ("c", "nope")],
            [("c", "a"), ("c", "nope")],
            id="multi-select-value-matches-no-option",
        ),
        # Names the form never rendered: ViaFormSubmit can carry fields a
        # scraper merged into Form.submit, so the fill path injects a hidden
        # input for each — one per value for a repeated key.
        pytest.param(
            "<input type='text' name='q'>",
            [("q", "rendered"), ("absent", "injected")],
            [("q", "rendered"), ("absent", "injected")],
            id="absent-scalar-injected",
        ),
        pytest.param(
            "<input type='text' name='q'>",
            [("q", "rendered"), ("absent", "a"), ("absent", "b")],
            [("q", "rendered"), ("absent", "a"), ("absent", "b")],
            id="absent-list-injected",
        ),
    ],
)
async def test_resolve_via_form_submit_submits_exactly_the_field_data(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    controls: str,
    field_data: FieldData,
    expected: list[tuple[str, str]],
) -> None:
    """The browser submits exactly ``field_data``, in document order.

    A value no control carries goes as an injected hidden input; one no option
    carries gets an injected ``<option>`` (``select_option`` alone would time
    out). Rendered state the override dropped must be undone.
    """
    pairs, _ = await _submit_staged_form(
        nav_transport,
        memory_session_factory,
        controls=controls,
        field_data=field_data,
    )

    assert pairs == expected


async def test_resolve_via_form_submit_navigates_to_the_forms_action(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Submitting navigates to the action URL and returns *that* page.

    The parent form page is staged from cache and never fetched; the response
    the step sees is the result page the submission landed on, with the
    submitted data encoded into its URL.
    """
    pairs, resp = await _submit_staged_form(
        nav_transport,
        memory_session_factory,
        controls="<input type='text' name='case_type'>",
        field_data=[("case_type", "Property Dispute")],
    )

    assert pairs == [("case_type", "Property Dispute")]
    assert resp.url.endswith("/results?case_type=Property+Dispute")
    assert "<pre id=" in resp.text  # the result page, not the form page


async def test_resolve_via_form_submit_event_target_postback(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """An ``__EVENTTARGET`` form submits programmatically (ASP.NET postback).

    There is no submit control, so ``submit_selector=None`` takes the JS
    submit path. The form still needs a visible element for
    ``wait_for_selector`` to resolve.
    """
    pairs, _ = await _submit_staged_form(
        nav_transport,
        memory_session_factory,
        controls="<input type='hidden' name='__EVENTTARGET' value=''>"
        "<input type='text' name='q' value='x'>",
        field_data=[("__EVENTTARGET", "btnNext")],
        submit_selector=None,
    )

    assert pairs == [("__EVENTTARGET", "btnNext"), ("q", "x")]


async def test_resolve_archive_form_submit_swallowed_button_downloads(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A download whose submit control was swallowed by bad HTML still fires.

    Regression: Court-PASS emits an unclosed ``<style>`` that turns the
    ``gvFiles`` download ``<input type=submit>`` into raw text, so the live DOM
    has no such element. ``_fill_form_fields`` then synthesizes a hidden input
    carrying the button's name/value; the submit_selector resolves to that
    hidden input, which cannot be ``click()``-ed (it is never visible). The
    download path must fall back to a bare ``form.submit()`` — its name=value is
    already on the form — so the POST reaches the server and the file downloads.
    """
    sf = memory_session_factory
    received: dict[str, str] = {}

    async def download(request: web.Request) -> web.Response:
        received.update(
            {
                k: v
                for k, v in (await request.post()).items()
                if isinstance(v, str)
            }
        )
        return web.Response(
            body=b"%PDF-1.7\nfake-pdf\n",
            headers={
                "Content-Type": "application/pdf",
                "Content-Disposition": 'attachment; filename="file.pdf"',
            },
        )

    app = web.Application()
    app.router.add_post("/dl", download)
    server = await start_app(app)
    try:
        button = "ctl00$cphMain$gvFiles$ctl02$bttnDownload"
        form_url = "https://staged.example/filing"
        # The download button lives *inside* an unclosed <style>, so the browser
        # parses it as raw text — there is no <input> element in the live DOM.
        form_body = (
            "<html><body>"
            f"<form id='Form2' method='post' action='{server.base_url}/dl'>"
            "<h1>Filing detail</h1>"
            "<input type='hidden' name='__VIEWSTATE' value=''>"
            "<style pdffontname='Times-Roman'> citation leakage text "
            f"<input type='submit' name='{button}' value='Download PDF'>"
            "</style></form></body></html>"
        ).encode()
        parent_id = await _insert_staged_parent(
            sf, url=form_url, body=form_body
        )

        file_url = f"{server.base_url}/dl"
        child_id = await _insert_request_row(sf, file_url)
        request = Request(
            request=HTTPRequestParams(
                method=HttpMethod.POST, url=file_url, timeout=30
            ),
            step="collect",
            archive=True,
            via=ViaFormSubmit(
                form_selector=Selector.CSS("#Form2"),
                submit_selector=f"input[name='{button}']",
                field_data=[
                    ("__VIEWSTATE", "vs-token"),
                    (button, "Download PDF"),
                ],
                description="file download",
            ),
        )
        handle = await nav_transport.acquire(0)
        queued = QueuedRequest(
            request=request, request_id=child_id, parent_request_id=parent_id
        )
        stream = await nav_transport.resolve_archive(handle, queued)
        chunks = b"".join([chunk async for chunk in stream])

        assert chunks.startswith(b"%PDF")
        # The swallowed button's name=value and the real hidden field both
        # reached the server via the fallback form.submit().
        assert received.get(button) == "Download PDF"
        assert received.get("__VIEWSTATE") == "vs-token"
    finally:
        await server.runner.cleanup()


async def test_resolve_archive_via_less_child_of_unstored_parent_downloads(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A via-less archive child goes to its own URL, whatever its parent stored.

    Its parent is there for lineage only, like a no-via child in ``resolve``:
    an archive step's own children have a parent with no stored body.
    """
    body = b"%PDF-1.7\nchained\n"
    server = await serve_archive_download(body)
    try:
        sf = memory_session_factory
        parent_id = await _insert_request_row(sf, f"{server.base_url}/a.pdf")
        file_url = f"{server.base_url}/file.bin"
        child_id = await _insert_request_row(sf, file_url)
        request = Request(
            request=HTTPRequestParams(method=HttpMethod.GET, url=file_url),
            step="collect",
            archive=True,
        )
        handle = await nav_transport.acquire(0)
        stream = await nav_transport.resolve_archive(
            handle,
            QueuedRequest(
                request=request,
                request_id=child_id,
                parent_request_id=parent_id,
            ),
        )
        try:
            assert b"".join([chunk async for chunk in stream]) == body
        finally:
            await nav_transport.finish_archiving(stream)
    finally:
        await server.aclose()


class _InlineFrame:
    """A fake frame for the inline-render archive tests."""


class _InlineResponse:
    """A fake Playwright response the inline-render branch can capture."""

    def __init__(
        self,
        url: str,
        content_type: str,
        status: int,
        frame: _InlineFrame,
        body: bytes | None,
    ) -> None:
        self.url = url
        self.status = status
        self.headers = {"content-type": content_type}
        self.frame = frame
        self.request = self
        self._body = body

    def is_navigation_request(self) -> bool:
        return True

    async def body(self) -> bytes:
        if self._body is None:
            # Headers arrived; the body never finishes.
            await asyncio.Event().wait()
        assert self._body is not None
        return self._body


class _InlinePage:
    """A fake page whose trigger navigates the main frame to ``responses``.

    The first response is the main frame's document.
    """

    def __init__(self, responses: list[_InlineResponse]) -> None:
        self.main_frame = responses[0].frame
        self.url = responses[0].url
        self.evaluated: list[str] = []
        self._responses = responses
        self._listeners: dict[str, list[Callable[[Any], None]]] = {}

    def on(self, event: str, listener: Callable[[Any], None]) -> None:
        self._listeners.setdefault(event, []).append(listener)

    def remove_listener(
        self, event: str, listener: Callable[[Any], None]
    ) -> None:
        self._listeners[event].remove(listener)

    async def wait_for_load_state(self, *_a: object, **_kw: object) -> None:
        return None

    async def evaluate(self, script: str) -> None:
        self.evaluated.append(script)

    async def navigate(self) -> None:
        for listener in self._listeners["request"]:
            listener(self._responses[0])
        for resp in self._responses:
            for listener in self._listeners["response"]:
                listener(resp)
        for listener in self._listeners["framenavigated"]:
            listener(self.main_frame)


def _archive_request(url: str) -> Request:
    return Request(
        request=HTTPRequestParams(method=HttpMethod.GET, url=url),
        step="collect",
        archive=True,
    )


async def test_inline_archive_body_that_never_finishes_times_out() -> None:
    """A stalled inline file fails the attempt at the request's timeout.

    ``Response.body()`` has no deadline of its own; the download branch
    bounds ``download.path()`` the same way.
    """
    url = "https://x/a.pdf"
    page = _InlinePage(
        [_InlineResponse(url, "application/pdf", 200, _InlineFrame(), None)]
    )
    t = PlaywrightTransport(_Scraper())

    with pytest.raises(TransientException) as excinfo:
        await asyncio.wait_for(
            t._await_download_or_inline(
                page,  # type: ignore[arg-type]
                _archive_request(url),
                page.navigate,
                timeout_ms=200,
            ),
            timeout=5,
        )

    assert excinfo.value.kind is TransientKind.ARCHIVE
    assert page.evaluated == ["window.stop()"]


async def test_inline_archive_error_page_is_not_its_embedded_file() -> None:
    """A 404 page that embeds a PDF fails as a 404, not as the PDF.

    The embedded file passes the inline-file test (a viewer page's PDF has
    to); the page the browser landed on decides first.
    """
    url = "https://x/missing-doc"
    page = _InlinePage(
        [
            _InlineResponse(url, "text/html", 404, _InlineFrame(), b"<html/>"),
            _InlineResponse(
                "https://x/static/help.pdf",
                "application/pdf",
                200,
                _InlineFrame(),
                b"%PDF-unrelated",
            ),
        ]
    )
    t = PlaywrightTransport(_Scraper())

    with pytest.raises(PersistentHTTPResponseException) as excinfo:
        await t._await_download_or_inline(
            page,  # type: ignore[arg-type]
            _archive_request(url),
            page.navigate,
            timeout_ms=1000,
        )

    assert excinfo.value.status_code == 404


async def test_inline_archive_prefers_the_main_frames_file() -> None:
    """The main frame's file wins over one a sub-frame loaded after it."""
    url = "https://x/doc"
    main = _InlineFrame()
    page = _InlinePage(
        [
            _InlineResponse(url, "application/pdf", 200, main, b"%PDF-main"),
            _InlineResponse(
                "https://x/ad.pdf",
                "application/pdf",
                200,
                _InlineFrame(),
                b"%PDF-ad",
            ),
        ]
    )
    t = PlaywrightTransport(_Scraper())

    stream = await t._await_download_or_inline(
        page,  # type: ignore[arg-type]
        _archive_request(url),
        page.navigate,
        timeout_ms=1000,
    )

    assert isinstance(stream, ArchiveStream)
    try:
        assert stream.url == url
        assert b"".join([chunk async for chunk in stream]) == b"%PDF-main"
    finally:
        await t.finish_archiving(stream)


async def test_inline_archive_of_an_empty_file_is_staged() -> None:
    """A file the browser shows inline with no bytes is a file, not a miss."""
    url = "https://x/export.json"
    page = _InlinePage(
        [_InlineResponse(url, "application/json", 200, _InlineFrame(), b"")]
    )
    t = PlaywrightTransport(_Scraper())

    stream = await t._await_download_or_inline(
        page,  # type: ignore[arg-type]
        _archive_request(url),
        page.navigate,
        timeout_ms=1000,
    )

    assert isinstance(stream, ArchiveStream)
    try:
        assert stream.url == url
        assert b"".join([chunk async for chunk in stream]) == b""
    finally:
        await t.finish_archiving(stream)


async def test_resolve_archive_saves_an_empty_inline_export(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A zero-byte text file the browser renders inline archives as empty."""

    async def export(_request: web.Request) -> web.Response:
        return web.Response(body=b"", content_type="text/plain")

    url = f"{await serve_routes({'/export.txt': export})}/export.txt"
    rid = await _insert_request_row(memory_session_factory, url)
    handle = await nav_transport.acquire(0)
    stream = await nav_transport.resolve_archive(
        handle, QueuedRequest(request=_archive_request(url), request_id=rid)
    )
    try:
        assert stream.status_code == 200
        assert b"".join([chunk async for chunk in stream]) == b""
    finally:
        await nav_transport.finish_archiving(stream)


# --- Request headers ------------------------------------------------------


class _HeaderedScraper(_Scraper):
    default_headers: ClassVar[dict[str, str]] = {"X-Court-Client": "jkent"}


@pytest.fixture
async def headered_transport(
    require_browser: None,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[PlaywrightTransport]:
    subject = PlaywrightTransport(
        _HeaderedScraper(),
        headless=True,
        db=_sql_manager(memory_session_factory),
    )
    await subject.open()
    try:
        yield subject
    finally:
        await subject.aclose()


#: ``X-Court-Client`` as each server path received it, ``None`` when absent.
_SeenHeaders = dict[str, str | None]


def _recording(
    seen: _SeenHeaders, origin: str, body: str = "", content_type: str = ""
) -> RouteHandler:
    async def handler(request: web.Request) -> web.Response:
        seen[f"{origin}{request.path}"] = request.headers.get("X-Court-Client")
        return web.Response(
            text=body,
            content_type=content_type or "text/html",
            headers={"Access-Control-Allow-Origin": "*"},
        )

    return handler


def _redirect(seen: _SeenHeaders, origin: str, to: str) -> RouteHandler:
    async def handler(request: web.Request) -> web.Response:
        seen[f"{origin}{request.path}"] = request.headers.get("X-Court-Client")
        raise web.HTTPFound(to)

    return handler


async def _resolve_url(
    transport: PlaywrightTransport,
    sf: async_sessionmaker[AsyncSession],
    url: str,
    *,
    headers: dict[str, str] | None = None,
) -> Response:
    handle = await transport.acquire(0)
    rid = await _insert_request_row(sf, url)
    request = Request(
        request=HTTPRequestParams(
            method=HttpMethod.GET, url=url, headers=headers
        ),
        step="parse",
    )
    return await transport.resolve(
        handle,
        QueuedRequest(request=request, request_id=rid),
        await_conditions=(
            WaitForLoadState("load", timeout=5000),
            WaitForSelector("#done", state="attached", timeout=5000),
        ),
    )


@pytest.mark.parametrize(
    ("url", "matches", "misses"),
    [
        (
            "HTTPS://Court.Example/a?b",
            "https://court.example/x",
            "https://court.example.evil/x",
        ),
        (
            "https://court.example:443/a",
            "https://court.example/x",
            "http://court.example/x",
        ),
        (
            "http://127.0.0.1:8080/a",
            "http://127.0.0.1:8080/x",
            "http://127.0.0.1:8081/x",
        ),
        ("http://[::1]:9/a", "http://[::1]:9/x", "http://[::1]/x"),
    ],
)
def test_origin_pattern_matches_only_its_origin(
    url: str, matches: str, misses: str
) -> None:
    pattern = _origin_pattern(url)
    assert pattern.search(matches)
    assert not pattern.search(misses)


async def test_scraper_headers_reach_only_the_requests_own_origin(
    headered_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """Same-origin subresources and redirects get the headers; others don't.

    A second local server (another port, so another origin) stands in for
    the third-party hosts a court page loads scripts and frames from.
    """
    seen: _SeenHeaders = {}
    other = await serve_routes(
        {
            "/s.js": _recording(seen, "other", "1;", "text/javascript"),
            "/frame": _recording(seen, "other"),
            "/x.json": _recording(seen, "other", "{}", "application/json"),
        }
    )
    page_html = (
        f"<html><head><script src='{other}/s.js'></script></head><body>"
        f"<iframe src='{other}/frame'></iframe><script>"
        f"Promise.all([fetch('/same.json'), fetch('{other}/x.json')])"
        ".then(() => {"
        "const d = document.createElement('div');"
        "d.id = 'done'; document.body.appendChild(d);"
        "});"
        "</script></body></html>"
    )
    own = await serve_routes(
        {
            "/start": _redirect(seen, "own", "/page"),
            "/page": _recording(seen, "own", page_html),
            "/same.json": _recording(seen, "own", "{}", "application/json"),
        }
    )

    await _resolve_url(
        headered_transport, memory_session_factory, f"{own}/start"
    )

    assert seen == {
        "own/start": "jkent",
        "own/page": "jkent",
        "own/same.json": "jkent",
        "other/s.js": None,
        "other/frame": None,
        "other/x.json": None,
    }


@pytest.mark.parametrize("registered", ["before", "after"])
async def test_scraper_headers_compose_with_other_routes(
    headered_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
    monkeypatch: pytest.MonkeyPatch,
    registered: str,
) -> None:
    """Another route that answers some requests and falls back on the rest.

    What it answers never reaches the network; what it passes on still
    gets the headers, whichever of the two routes was added first.
    """
    seen: _SeenHeaders = {}
    page_html = (
        "<html><body><script>"
        "Promise.all([fetch('/stored.json'), fetch('/live.json')])"
        ".then(() => {"
        "const d = document.createElement('div');"
        "d.id = 'done'; document.body.appendChild(d);"
        "});"
        "</script></body></html>"
    )
    base = await serve_routes(
        {
            "/page": _recording(seen, "own", page_html),
            "/stored.json": _recording(seen, "own", "{}", "application/json"),
            "/live.json": _recording(seen, "own", "{}", "application/json"),
        }
    )

    async def answer_stored(route: Route) -> None:
        if route.request.url.endswith("/stored.json"):
            await route.fulfill(body="{}", content_type="application/json")
        else:
            await route.fallback()

    handle = await headered_transport.acquire(0)
    if registered == "before":
        await handle.page.route("**/*", answer_stored)
    else:
        apply = headered_transport._apply_request_headers

        async def apply_then_route(
            page: Page, request: Request
        ) -> Callable[[], Awaitable[None]]:
            remove = await apply(page, request)
            await page.route("**/*", answer_stored)
            return remove

        monkeypatch.setattr(
            headered_transport, "_apply_request_headers", apply_then_route
        )

    await _resolve_url(
        headered_transport, memory_session_factory, f"{base}/page"
    )

    assert seen == {"own/page": "jkent", "own/live.json": "jkent"}


@pytest.mark.xfail(
    strict=True,
    reason="Playwright re-sends a route's header overrides on every redirect "
    "hop without offering the hop to routes",
)
async def test_scraper_headers_do_not_follow_a_cross_origin_redirect(
    headered_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    seen: _SeenHeaders = {}
    other = await serve_routes(
        {
            "/landing": _recording(
                seen, "other", "<html><body><p id='done'></p></body></html>"
            )
        }
    )
    own = await serve_routes(
        {"/start": _redirect(seen, "own", f"{other}/landing")}
    )

    await _resolve_url(
        headered_transport, memory_session_factory, f"{own}/start"
    )

    assert seen == {"own/start": "jkent", "other/landing": None}


async def test_request_headers_end_with_their_request(
    headered_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A request's own header override is gone by the page's next request."""
    seen: list[str | None] = []

    async def page(request: web.Request) -> web.Response:
        seen.append(request.headers.get("X-Court-Client"))
        return web.Response(
            text="<html><body><p id='done'></p></body></html>",
            content_type="text/html",
        )

    base = await serve_routes({"/page": page})
    sf = memory_session_factory

    await _resolve_url(
        headered_transport, sf, f"{base}/page", headers={"x-court-client": "1"}
    )
    await _resolve_url(headered_transport, sf, f"{base}/page")

    assert seen == ["1", "jkent"]


async def test_request_headers_last_while_the_step_waits_on_the_page(
    headered_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """A fetch the page starts after the resolve (autowait) gets them too.

    The step's autowait keeps using the resolved page, so its route stays
    until the page is reset for the next request, which removes it.
    """
    seen: list[str | None] = []

    async def late(request: web.Request) -> web.Response:
        seen.append(request.headers.get("X-Court-Client"))
        return web.Response(text="{}", content_type="application/json")

    base = await serve_routes(
        {
            "/page": _recording(
                {}, "own", "<html><body><p id='done'></p></body></html>"
            ),
            "/late.json": late,
        }
    )
    url = f"{base}/page"
    late_fetch = "fetch('/late.json').then(r => r.status)"

    await _resolve_url(
        headered_transport,
        memory_session_factory,
        url,
        headers={"x-court-client": "1"},
    )
    handle = headered_transport._handles[0]
    await handle.page.evaluate(late_fetch)

    # Reused: the reset leaves the page on about:blank, so go back to the
    # origin around the transport (no route of its own) to fetch from it.
    assert await headered_transport.acquire(0) is handle
    await handle.page.goto(url)
    await handle.page.evaluate(late_fetch)

    assert seen == ["1", None]


async def test_archive_download_carries_scraper_headers(
    headered_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    serve_routes: ServeRoutes,
) -> None:
    """The file's own request gets the headers too."""
    seen: _SeenHeaders = {}

    async def file_(request: web.Request) -> web.Response:
        seen[request.path] = request.headers.get("X-Court-Client")
        return web.Response(
            body=b"%PDF-1.7\n",
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Disposition": 'attachment; filename="file.bin"',
            },
        )

    base = await serve_routes({"/file.bin": file_})
    url = f"{base}/file.bin"
    handle = await headered_transport.acquire(0)
    rid = await _insert_request_row(memory_session_factory, url)
    request = Request(
        request=HTTPRequestParams(method=HttpMethod.GET, url=url),
        step="collect",
        archive=True,
    )
    stream = await headered_transport.resolve_archive(
        handle, QueuedRequest(request=request, request_id=rid)
    )
    await headered_transport.finish_archiving(stream)

    assert seen == {"/file.bin": "jkent"}


# --- Crash recovery (browser-free) ----------------------------------------


class _EventlessPage:
    """A fake page's event registry, for fakes that fire no events."""

    def on(self, _event: str, _listener: object) -> None:
        return None

    def remove_listener(self, _event: str, _listener: object) -> None:
        return None


class _RecoveryTransport(PlaywrightTransport):
    """Transport with a browser-free rebuild step for recovery tests.

    Overrides the single browser-touching method ``_rebuild_context`` with a
    counter that yields once (as the real rebuild awaits the engine), so the
    generation / single-flight logic is exercisable without launching a
    browser.
    """

    def __init__(self) -> None:
        super().__init__(_Scraper())
        self.rebuild_count = 0
        # A non-None sentinel so _require_context() / acquire don't trip the
        # "used before open()" guard during recovery tests.
        self._context = object()  # type: ignore[assignment]

    @override
    async def _rebuild_context(self) -> None:
        self.rebuild_count += 1
        await asyncio.sleep(0)
        self._context = object()  # type: ignore[assignment]


class TestPlaywrightTransportRecoverable(RecoverableConformance):
    """Run the crash-recovery conformance suite against a browser-free subject."""

    @pytest.fixture
    @override
    def subject(self) -> _RecoveryTransport:
        return _RecoveryTransport()

    @override
    def make_subject(self) -> _RecoveryTransport:
        return _RecoveryTransport()

    @override
    def dead_exc(self) -> BaseException:
        return Exception("Connection closed")


async def test_resolve_remaps_dead_connection_and_poisons_handle() -> None:
    """A dead-connection in _resolve poisons the handle + raises transient."""

    class _StubPage:
        def is_closed(self) -> bool:
            return False

        async def close(self) -> None:
            return None

    class _StubHandle:
        def __init__(self) -> None:
            self.page = _StubPage()
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    t = PlaywrightTransport(_Scraper(), db=object())  # type: ignore[arg-type]
    handle = _StubHandle()
    t._handles[0] = handle  # type: ignore[assignment]

    async def _boom(
        _handle: object,
        _queued: object,
        _await: Sequence[object],
    ) -> Response:
        raise Exception("Connection closed")

    t._resolve = _boom  # type: ignore[assignment, method-assign]

    with pytest.raises(TransientException):
        await t.resolve(handle, _queued_for("https://example.com/p"))  # type: ignore[arg-type]

    # The handle was poisoned (removed from the cache) and closed.
    assert 0 not in t._handles
    assert handle.closed is True


async def test_resolve_remaps_playwright_timeout_to_transient() -> None:
    """A Playwright timeout in _resolve becomes a transient (handle kept).

    A slow page load or an await_list selector that never appears is
    retryable, not a hard/structural failure — so the worker retries with
    backoff rather than marking the request failed. The page is still alive,
    so the handle must NOT be poisoned.
    """
    t = PlaywrightTransport(_Scraper(), db=object())  # type: ignore[arg-type]
    sentinel = object()
    t._handles[0] = sentinel  # type: ignore[assignment]

    async def _timeout(
        _handle: object,
        _queued: object,
        _await: Sequence[object],
    ) -> Response:
        raise PlaywrightTimeoutError("Timeout 15000ms exceeded")

    t._resolve = _timeout  # type: ignore[assignment, method-assign]

    with pytest.raises(TransientException, match="timeout"):
        await t.resolve(sentinel, _queued_for("https://example.com/p"))  # type: ignore[arg-type]
    # Handle untouched: a timeout doesn't kill the connection.
    assert t._handles[0] is sentinel


async def test_resolve_snapshots_dom_on_timeout() -> None:
    """An await timeout still snapshots the DOM, carried on ResolveTimeout.

    Mirrors the old driver: capture the (partial) page on timeout so the
    failed attempt is inspectable, then raise a (transient) ResolveTimeout
    carrying that snapshot for the worker to persist before retrying.
    """

    class _FakePage(_EventlessPage):
        url = "https://example.com/x"

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def goto(
            self,
            _url: str,
            wait_until: object = None,
            timeout: object = None,
        ) -> None:
            return None

        async def wait_for_selector(
            self, _selector: str, state: object = None, timeout: object = None
        ) -> None:
            raise PlaywrightTimeoutError(f"Timeout {timeout}ms exceeded")

        async def evaluate(self, script: str) -> None:
            self.calls.append(script)

        async def content(self) -> str:
            self.calls.append("content")
            return "<html>partial</html>"

    class _FakeHandle:
        def __init__(self) -> None:
            self.page = _FakePage()
            self.incidental_requests: list[IncidentalCapture] = []
            self.current_parent_request_id: int | None = None

        def clear_request_state(self) -> None:
            self.incidental_requests = []

        async def drain_captures(self, timeout: float = 10.0) -> None:
            return None

    class _FakeDB:
        def __init__(self) -> None:
            self.replaced: list[tuple[object, ...]] = []

        async def replace_incidental_requests(self, *a: object) -> list[int]:
            self.replaced.append(a)
            return []

    db = _FakeDB()
    t = PlaywrightTransport(_Scraper(), db=db)  # type: ignore[arg-type]
    queued = QueuedRequest(
        request=_request_for("https://example.com/x"), request_id=7
    )

    handle = _FakeHandle()
    with pytest.raises(ResolveTimeout) as excinfo:
        await t._resolve(
            handle,  # type: ignore[arg-type]
            queued,
            [WaitForSelector("#missing")],
        )
    snapshot = excinfo.value.debug_response
    assert snapshot is not None
    assert snapshot.text == "<html>partial</html>"
    assert snapshot.url == "https://example.com/x"
    # The runaway load is stopped before the snapshot: Playwright's timeout
    # only ends the wait, so window.stop() must abort the browser-side load.
    assert handle.page.calls == ["window.stop()", "content"]
    # Nothing captured still replaces: an earlier attempt's captures go.
    assert db.replaced == [(7, [])]


@pytest.mark.parametrize("element", ["times out", "is missing"])
async def test_resolve_via_timeout_snapshots_like_a_plain_one(
    element: str,
) -> None:
    """A via whose element wait times out takes the plain timeout path.

    ``execute_via_navigation`` hands its Playwright timeouts back as
    transients; ``_resolve`` must still stop the load, snapshot the partial
    DOM onto a ``ResolveTimeout`` and replace the incidentals. A via that
    fails for any other reason (an element that is simply not there)
    propagates as it was raised.
    """

    class _FakePage(_EventlessPage):
        url = "https://example.com/parent"

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def wait_for_selector(
            self, _selector: str, **kwargs: object
        ) -> None:
            if element == "times out":
                raise PlaywrightTimeoutError(f"Timeout {kwargs['timeout']}ms")

        async def evaluate(self, script: str) -> None:
            self.calls.append(script)

        async def content(self) -> str:
            self.calls.append("content")
            return "<html>parent</html>"

    class _FakeHandle:
        def __init__(self) -> None:
            self.page = _FakePage()
            self.incidental_requests: list[IncidentalCapture] = []

        def clear_request_state(self) -> None:
            self.incidental_requests = []

        def capture_paused(self) -> contextlib.nullcontext[None]:
            return contextlib.nullcontext()

        async def drain_captures(self, timeout: float = 10.0) -> None:
            return None

    class _FakeDB:
        def __init__(self) -> None:
            self.replaced: list[tuple[object, ...]] = []

        async def replace_incidental_requests(self, *a: object) -> list[int]:
            self.replaced.append(a)
            return []

    async def _staged(*_a: object, **_kw: object) -> bool:
        return True

    db = _FakeDB()
    t = PlaywrightTransport(_Scraper(), db=db)  # type: ignore[arg-type]
    t._stage_parent_tab = _staged  # type: ignore[method-assign]
    request = Request(
        request=HTTPRequestParams(
            method=HttpMethod.GET, url="https://example.com/child"
        ),
        step="parse",
        via=ViaLink(selector=Selector.CSS("#go"), description="to child"),
    )
    queued = QueuedRequest(request=request, request_id=7, parent_request_id=3)
    handle = _FakeHandle()

    with pytest.raises(TransientException) as excinfo:
        await t._resolve(handle, queued, [])  # type: ignore[arg-type]

    if element == "is missing":
        assert type(excinfo.value) is TransientException
        assert db.replaced == []
        return
    assert isinstance(excinfo.value, ResolveTimeout)
    snapshot = excinfo.value.debug_response
    assert snapshot is not None
    assert snapshot.text == "<html>parent</html>"
    assert handle.page.calls == ["window.stop()", "content"]
    assert db.replaced == [(7, [])]


async def test_resolve_goto_honors_request_timeout() -> None:
    """The request's timeout reaches page.goto as milliseconds.

    A ``(connect, read)`` tuple uses the read element; an unset timeout
    falls back to the transport's own timeout (never Playwright's default).
    """

    class _FakePage(_EventlessPage):
        url = "https://example.com/x"

        def __init__(self) -> None:
            self.goto_kwargs: dict[str, object] = {}

        async def goto(self, _url: str, **kwargs: object) -> None:
            self.goto_kwargs = kwargs

        async def content(self) -> str:
            return "<html>ok</html>"

    class _FakeHandle:
        def __init__(self) -> None:
            self.page = _FakePage()
            self.incidental_requests: list[IncidentalCapture] = []

        def clear_request_state(self) -> None:
            self.incidental_requests = []

        async def drain_captures(self, timeout: float = 10.0) -> None:
            return None

    class _FakeDB:
        async def replace_incidental_requests(self, *_a: object) -> list[int]:
            return []

    t = PlaywrightTransport(
        _Scraper(),
        db=_FakeDB(),  # type: ignore[arg-type]
        timeout=7.5,
    )

    cases: tuple[tuple[dict[str, Any], float], ...] = (
        ({"timeout": 45}, 45000.0),
        ({"timeout": (5, 90)}, 90000.0),
        ({}, 7500.0),  # unset -> the transport's timeout
    )
    for extra, expected in cases:
        request = Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET,
                url="https://example.com/x",
                **extra,
            ),
            step="parse",
        )
        handle = _FakeHandle()
        await t._resolve(
            handle,  # type: ignore[arg-type]
            QueuedRequest(request=request, request_id=7),
            [],
        )
        assert handle.page.goto_kwargs.get("timeout") == expected


@pytest.mark.parametrize("with_handler", [False, True], ids=["plain", "race"])
async def test_await_conditions_without_a_timeout_use_the_requests(
    with_handler: bool,
) -> None:
    """An await condition with no ``timeout`` waits the request's, not 30 s.

    Its own ``timeout`` still wins. Both paths apply conditions: the plain
    loop, and the race against an interstitial handler's waitlist.
    """

    class _FakePage(_EventlessPage):
        url = "https://example.com/x"

        def __init__(self) -> None:
            self.waits: dict[str, object] = {}

        async def goto(self, _url: str, **_kwargs: object) -> None:
            return None

        async def wait_for_selector(
            self, selector: str, **kwargs: object
        ) -> None:
            if selector == ".interstitial":
                # The handler's marker never appears: it loses the race.
                raise PlaywrightTimeoutError("absent")
            self.waits[selector] = kwargs["timeout"]

        async def wait_for_load_state(
            self, state: str, **kwargs: object
        ) -> None:
            self.waits[state] = kwargs["timeout"]

        async def wait_for_url(self, url: str, **kwargs: object) -> None:
            self.waits[url] = kwargs["timeout"]

        async def content(self) -> str:
            return "<html>ok</html>"

    class _FakeHandle:
        def __init__(self) -> None:
            self.page = _FakePage()
            self.incidental_requests: list[IncidentalCapture] = []

        def clear_request_state(self) -> None:
            return None

        async def drain_captures(self, timeout: float = 10.0) -> None:
            return None

    class _FakeDB:
        async def replace_incidental_requests(self, *_a: object) -> list[int]:
            return []

    class _AbsentHandler(InterstitialHandler):
        def waitlist(self) -> list[WaitCondition]:
            return [WaitForSelector(".interstitial", timeout=1)]

        async def navigate_through(self, page: Page) -> None:
            raise AssertionError("never present")

    t = PlaywrightTransport(_Scraper(), db=_FakeDB())  # type: ignore[arg-type]
    if with_handler:
        t._interstitial_handlers = [_AbsentHandler()]
    request = Request(
        request=HTTPRequestParams(
            method=HttpMethod.GET, url="https://example.com/x", timeout=12
        ),
        step="parse",
    )
    handle = _FakeHandle()
    await t._resolve(
        handle,  # type: ignore[arg-type]
        QueuedRequest(request=request, request_id=7),
        [
            WaitForSelector(".content"),
            WaitForSelector(".own", timeout=500),
            WaitForLoadState("networkidle"),
            WaitForURL("**/x"),
        ],
    )
    assert handle.page.waits == {
        ".content": 12000.0,
        ".own": 500,
        "networkidle": 12000.0,
        "**/x": 12000.0,
    }


async def test_resolve_snapshot_is_the_dom_as_utf8() -> None:
    """The DOM snapshot is the serialized text, its bytes that text as UTF-8.

    ``page.content()`` keeps the page's own ``<meta charset>``; neither the
    text nor the stored bytes follow that stale windows-1252 declaration.
    """
    html = (
        '<html><head><meta charset="windows-1252"></head>'
        "<body>caf\xe9</body></html>"
    )

    class _FakePage(_EventlessPage):
        url = "https://example.com/x"

        async def goto(self, _url: str, **_kwargs: object) -> None:
            return None

        async def content(self) -> str:
            return html

    class _FakeHandle:
        def __init__(self) -> None:
            self.page = _FakePage()
            self.incidental_requests: list[IncidentalCapture] = []

        def clear_request_state(self) -> None:
            self.incidental_requests = []

        async def drain_captures(self, timeout: float = 10.0) -> None:
            return None

    class _FakeDB:
        async def replace_incidental_requests(self, *_a: object) -> list[int]:
            return []

    t = PlaywrightTransport(_Scraper(), db=_FakeDB())  # type: ignore[arg-type]
    response = await t._resolve(
        _FakeHandle(),  # type: ignore[arg-type]
        QueuedRequest(
            request=_request_for("https://example.com/x"), request_id=7
        ),
        [],
    )
    assert response.text == html
    assert response.content.decode("utf-8") == html


async def test_resolve_propagates_non_dead_error_unwrapped() -> None:
    """A non-dead error from _resolve is not re-mapped and not poisoned."""
    t = PlaywrightTransport(_Scraper(), db=object())  # type: ignore[arg-type]
    sentinel = object()
    t._handles[0] = sentinel  # type: ignore[assignment]

    async def _boom(
        _handle: object,
        _queued: object,
        _await: Sequence[object],
    ) -> Response:
        raise ValueError("ordinary parse failure")

    t._resolve = _boom  # type: ignore[assignment, method-assign]

    with pytest.raises(ValueError, match="ordinary parse failure"):
        await t.resolve(sentinel, _queued_for("https://example.com/p"))  # type: ignore[arg-type]
    # Handle untouched: only dead-connection errors poison.
    assert t._handles[0] is sentinel


#: Navigation failures as each engine words them, measured against a closed
#: port, an unresolvable host, a server that resets or hangs up, a truncated
#: body, a self-signed certificate and malformed URLs.
_NAVIGATION_FAILURES = {
    # Chromium.
    "net::ERR_CONNECTION_REFUSED at http://127.0.0.1:9/": True,
    "net::ERR_NAME_NOT_RESOLVED at http://no-such-host.invalid/": True,
    "net::ERR_CONNECTION_RESET at http://127.0.0.1:9/": True,
    "net::ERR_EMPTY_RESPONSE at http://127.0.0.1:9/": True,
    "net::ERR_CERT_AUTHORITY_INVALID at https://localhost:9/": False,
    "net::ERR_ABORTED at foo://bar/": False,
    "Protocol error (Page.navigate): Cannot navigate to invalid URL": False,
    # Firefox and camoufox.
    "NS_ERROR_CONNECTION_REFUSED": True,
    "NS_ERROR_UNKNOWN_HOST": True,
    "NS_ERROR_NET_RESET": True,
    "NS_ERROR_NET_PARTIAL_TRANSFER": True,
    "SSL_ERROR_UNKNOWN": False,
    "NS_ERROR_UNKNOWN_PROTOCOL": False,
    "NS_BINDING_ABORTED": False,
    'Protocol error (Page.navigate): Invalid url: "http://exa mple.com/"': False,
}


@pytest.mark.parametrize(
    ("message", "transient"), list(_NAVIGATION_FAILURES.items())
)
def test_is_network_error_only_for_connection_failures(
    message: str, transient: bool
) -> None:
    """The network's failures are retried; a certificate, a malformed URL
    and an abort are not the network's, and stay as they were."""
    assert _is_network_error(PlaywrightError(f"Page.goto: {message}")) is (
        transient
    )


async def test_resolve_remaps_network_error_and_keeps_handle() -> None:
    """A navigation the network failed is a NETWORK transient; the page is
    still alive, so the handle is kept."""
    t = PlaywrightTransport(_Scraper(), db=object())  # type: ignore[arg-type]
    sentinel = object()
    t._handles[0] = sentinel  # type: ignore[assignment]

    async def _reset(
        _handle: object,
        _queued: object,
        _await: Sequence[object],
    ) -> Response:
        raise PlaywrightError("Page.goto: NS_ERROR_NET_RESET")

    t._resolve = _reset  # type: ignore[assignment, method-assign]

    with pytest.raises(TransientException) as excinfo:
        await t.resolve(sentinel, _queued_for("https://example.com/p"))  # type: ignore[arg-type]
    assert excinfo.value.kind is TransientKind.NETWORK
    assert excinfo.value.url == "https://example.com/p"
    assert t._handles[0] is sentinel


async def test_reset_for_reuse_stops_inflight_navigation() -> None:
    """``reset_for_reuse`` aborts any in-flight navigation before its goto.

    A timed-out/abandoned goto keeps navigating in the browser after
    Playwright stops waiting; window.stop() must fire before the about:blank
    goto so the two don't race ("interrupted by another navigation"). A
    failing stop (e.g. the execution context died as the navigation
    committed) must not break the reset.
    """

    class _RecordingPage:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def on(self, _event: str, _listener: object) -> None:
            return None

        async def evaluate(self, script: str) -> None:
            self.calls.append(script)

        async def goto(self, url: str, wait_until: object = None) -> None:
            self.calls.append(f"goto:{url}")

    page = _RecordingPage()
    await WorkerPage(page, set()).reset_for_reuse()  # type: ignore[arg-type]
    assert page.calls == ["window.stop()", "goto:about:blank"]

    class _StopDiesPage(_RecordingPage):
        @override
        async def evaluate(self, script: str) -> None:
            raise PlaywrightError("Execution context was destroyed")

    dying = _StopDiesPage()
    await WorkerPage(dying, set()).reset_for_reuse()  # type: ignore[arg-type]
    assert dying.calls == ["goto:about:blank"]


async def test_acquire_rebuilds_page_when_reset_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Any reset_for_reuse failure discards the page and builds a fresh one.

    Seen in the wild when a prior slow/timed-out request leaves the reused
    page mid-navigation: the reset's about:blank goto raises ``interrupted
    by another navigation`` / ``NS_BINDING_ABORTED``, which matches none of
    ``should_restart``'s dead-connection strings. That must yield a fresh
    page (with a warning logged), not a hard request failure.
    """

    class _StalePage:
        """Reports itself open but refuses the reset navigation."""

        def __init__(self) -> None:
            self.closed = False

        def is_closed(self) -> bool:
            return False

        def on(self, _event: str, _listener: object) -> None:
            return None

        async def close(self) -> None:
            self.closed = True

        async def goto(self, _url: str, wait_until: object = None) -> None:
            raise PlaywrightError(
                'Page.goto: Navigation to "about:blank" is interrupted '
                'by another navigation to "about:blank"'
            )

    class _FreshPage:
        def is_closed(self) -> bool:
            return False

        def on(self, _event: str, _listener: object) -> None:
            return None

        async def route(self, _url: object, _handler: object) -> None:
            return None

    class _Context:
        async def new_page(self) -> object:
            return _FreshPage()

    t = PlaywrightTransport(_Scraper())
    t._context = _Context()  # type: ignore[assignment]
    stale_page = _StalePage()
    stale = WorkerPage(stale_page, set())  # type: ignore[arg-type]
    t._handles[0] = stale

    with caplog.at_level(
        "WARNING",
        logger="jkent.driver.unified_driver.transport.playwright_transport",
    ):
        handle = await t.acquire(0)

    assert handle is not stale
    # ``__class__``, not ``isinstance``: ``handle.page`` is typed ``Page`` and
    # the stub does not subclass it, so a type checker reads the isinstance
    # narrowing as unreachable.
    assert handle.page.__class__ is _FreshPage
    assert t._handles[0] is handle
    # The unusable page was closed (cancelling its orphan navigation).
    assert stale_page.closed
    # The swallowed failure stays observable.
    assert any("reset_for_reuse" in r.message for r in caplog.records)


async def test_acquire_escalates_to_single_flight_restart() -> None:
    """A dead new_page() escalates to restart and retries once."""

    class _DeadOnceContext:
        """Fails new_page with a dead-connection error until rebuilt."""

        def __init__(self) -> None:
            self.alive = False

        async def new_page(self) -> object:
            if not self.alive:
                raise Exception("Connection closed")
            return object()

    class _EscalatingTransport(PlaywrightTransport):
        def __init__(self) -> None:
            super().__init__(_Scraper())
            self._dead_once = _DeadOnceContext()
            self._context = self._dead_once  # type: ignore[assignment]
            self.rebuild_count = 0

        @override
        async def _rebuild_context(self) -> None:
            self.rebuild_count += 1
            self._dead_once.alive = True

    t = _EscalatingTransport()
    # new_page raises dead -> restart() rebuilds -> retry succeeds.
    page = await t._new_page()
    assert page is not None
    assert t.rebuild_count == 1
    assert t.generation == 1


async def test_a_late_dead_new_page_does_not_restart_twice() -> None:
    """A failure that lands after a racer's restart does not restart again.

    Worker B's ``new_page`` is in flight on the dead context when worker A's
    fails, restarts and bumps the generation; B's failure then arrives. B
    saw generation 0 when it started, so its restart must be the no-op one.
    """
    b_may_fail = asyncio.Event()

    class _DeadContext:
        def __init__(self) -> None:
            self.calls = 0

        async def new_page(self) -> object:
            self.calls += 1
            if self.calls == 1:
                # B: still waiting on the dead connection.
                await b_may_fail.wait()
            raise Exception("Connection closed")

    class _LiveContext:
        async def new_page(self) -> object:
            return object()

    class _CountingTransport(PlaywrightTransport):
        def __init__(self) -> None:
            super().__init__(_Scraper())
            self._context = _DeadContext()  # type: ignore[assignment]
            self.rebuild_count = 0

        @override
        async def _rebuild_context(self) -> None:
            self.rebuild_count += 1
            self._context = _LiveContext()  # type: ignore[assignment]
            b_may_fail.set()

    t = _CountingTransport()
    worker_b = asyncio.create_task(t._new_page())
    await asyncio.sleep(0)  # B is now parked inside the dead new_page
    await t._new_page()  # A: fails, restarts, retries on the live context
    await worker_b
    assert t.rebuild_count == 1
    assert t.generation == 1


async def test_restart_closes_the_handles_it_drops() -> None:
    """Every cached page is closed, not just forgotten, even if a close fails.

    A restart that then cannot rebuild (a persistent context) leaves the old
    browser up, so a forgotten page would stay open in it.
    """

    class _Handle:
        def __init__(self, *, fails: bool) -> None:
            self.fails = fails
            self.closed = False

        async def close(self) -> None:
            self.closed = True
            if self.fails:
                raise Exception("Connection closed")

    t = _RecoveryTransport()
    handles = [_Handle(fails=True), _Handle(fails=False)]
    t._handles = cast("dict[int, WorkerPage]", dict(enumerate(handles)))
    await t.restart(t.generation)
    assert t._handles == {}
    assert [h.closed for h in handles] == [True, True]
    assert t.rebuild_count == 1


async def test_acquire_transient_when_restart_cannot_rebuild() -> None:
    """If new_page stays dead after restart, surface a TransientException."""

    class _AlwaysDeadContext:
        async def new_page(self) -> object:
            raise Exception("Connection closed")

    class _NoEngineTransport(PlaywrightTransport):
        def __init__(self) -> None:
            super().__init__(_Scraper())
            self._context = _AlwaysDeadContext()  # type: ignore[assignment]

        @override
        async def _rebuild_context(self) -> None:
            # No-op rebuild: the context stays dead, mirroring an engine
            # that "restarted" but the connection is still gone.
            return None

    t = _NoEngineTransport()
    with pytest.raises(TransientException):
        await t._new_page()


@pytest.mark.parametrize(
    "launch_error",
    [
        PlaywrightTimeoutError("Timeout 180000ms exceeded"),
        PlaywrightError("Browser closed"),
    ],
)
async def test_acquire_transient_when_the_relaunch_fails(
    launch_error: Exception,
) -> None:
    """A replacement browser that fails to launch is a crash to retry."""

    class _AlwaysDeadContext:
        async def new_page(self) -> object:
            raise Exception("Connection closed")

    class _FailingRelaunchTransport(PlaywrightTransport):
        def __init__(self) -> None:
            super().__init__(_Scraper())
            self._context = _AlwaysDeadContext()  # type: ignore[assignment]

        @override
        async def _rebuild_context(self) -> None:
            raise launch_error

    t = _FailingRelaunchTransport()
    with pytest.raises(TransientException) as excinfo:
        await t._new_page()
    assert excinfo.value.kind is TransientKind.BROWSER_CRASH
    assert excinfo.value.__cause__ is launch_error
    # Not rebuilt, so the retry's acquire restarts again.
    assert t.generation == 0


# --- Crash recovery (browser-gated) ---------------------------------------


async def test_real_restart_reassigns_context_and_clears_handles(
    transport: PlaywrightTransport,
) -> None:
    """A real engine restart rebuilds the context and clears all handles."""
    await transport.acquire(0)
    old_context = transport._context
    assert transport._handles
    await transport.restart(transport.generation)
    assert transport._handles == {}
    assert transport._context is not old_context
    assert transport.generation == 1


# --- Full Transport conformance over a real browser -----------------------


class PlaywrightArchiveConformance(TransportConformance[PlaywrightTransport]):
    """``TransportConformance`` with the archive methods a Playwright binding needs.

    ``resolve_archive`` on Playwright needs a ``via``-driven download, which
    the base suite's plain GET cannot trigger, so these stand up an
    attachment endpoint and a parent page and drive the download through a
    ``ViaLink``. Shared by the chromium and camoufox bindings: the download
    event is the engine's, not the transport's.
    """

    @override
    async def test_resolve_archive_metadata_and_chunks(
        self,
        subject: PlaywrightTransport,
    ) -> None:
        """``resolve_archive`` yields valid metadata then ``bytes`` chunks.

        Overridden: Playwright needs a ``via``-driven download, so this stands
        up an attachment endpoint + parent page, lands the worker on the
        parent, and drives the download via a ``ViaLink``.
        """
        server, queued, body = await self._stage_archive()
        try:
            await subject.open()
            handle = await subject.acquire(0)
            await handle.page.goto(
                f"{server.base_url}/parent", wait_until="domcontentloaded"
            )
            stream = await subject.resolve_archive(handle, queued)
            try:
                assert isinstance(stream, ArchiveStream)
                assert isinstance(stream.status_code, int)
                assert 100 <= stream.status_code < 600
                assert isinstance(stream.headers, dict)
                assert isinstance(stream.url, str)
                assert stream.url

                chunks = [chunk async for chunk in stream]
                assert all(isinstance(chunk, bytes) for chunk in chunks)
                assert b"".join(chunks) == body
            finally:
                await subject.finish_archiving(stream)
            await subject.aclose()
        finally:
            await server.runner.cleanup()

    @override
    async def test_archive_stream_is_single_consumption(
        self,
        subject: PlaywrightTransport,
    ) -> None:
        """A second iteration raises rather than replaying the staged file.

        Overridden for the same reason as the metadata test: the download
        needs a ``via``-driven trigger from a parent page.
        """
        server, queued, _body = await self._stage_archive()
        try:
            await subject.open()
            handle = await subject.acquire(0)
            await handle.page.goto(
                f"{server.base_url}/parent", wait_until="domcontentloaded"
            )
            stream = await subject.resolve_archive(handle, queued)
            try:
                assert [chunk async for chunk in stream]
                with pytest.raises(RuntimeError):
                    _ = [chunk async for chunk in stream]
            finally:
                await subject.finish_archiving(stream)
            await subject.aclose()
        finally:
            await server.runner.cleanup()

    @override
    async def test_finish_archiving_is_no_throw(
        self,
        subject: PlaywrightTransport,
    ) -> None:
        """``finish_archiving`` is no-throw and removes the staged temp file."""
        server, queued, body = await self._stage_archive()
        try:
            await subject.open()
            handle = await subject.acquire(0)
            await handle.page.goto(
                f"{server.base_url}/parent", wait_until="domcontentloaded"
            )
            stream = await subject.resolve_archive(handle, queued)
            staged_path = stream.file_path  # type: ignore[attr-defined]
            async for _ in stream:
                pass
            assert Path(staged_path).exists()
            await subject.finish_archiving(stream)
            assert not Path(staged_path).exists()
            await subject.aclose()
        finally:
            await server.runner.cleanup()

    @staticmethod
    async def _stage_archive() -> tuple[StartedServer, QueuedRequest, bytes]:
        """Serve an attachment endpoint + parent page; build the archive request.

        The body spans several of ``FileArchiveStream``'s 64 KiB chunks, so a
        stream that stops early is visible in the joined bytes.
        """
        body = b"%PDF-1.7\nconformance-pdf\n" + bytes(range(256)) * 512
        server = await serve_archive_download(body)
        request = Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET,
                url=f"{server.base_url}/file.bin",
                timeout=30,
            ),
            step="collect",
            archive=True,
            via=ViaLink(
                selector=Selector.CSS("#dl"),
                description="download link",
            ),
        )
        # No parent_request_id: the worker is landed on the parent page
        # directly, so resolve_archive does not touch the DB to stage.
        return server, QueuedRequest(request=request, request_id=1), body


class TestPlaywrightTransportConformance(PlaywrightArchiveConformance):
    """Run the shared ``Transport`` conformance suite over a real browser.

    Playwright is tested against a real headless chromium browser, not a
    stubbed engine: the engine/page lifecycle and navigation are the
    behavior, so a stub would assert nothing meaningful. These tests skip
    cleanly where no browser is installed.

    Response fidelity (served HTML round-trips, await-conditions applied,
    incidentals captured, parent staging) is covered by the navigation tests
    above, downloaded-bytes fidelity by ``test_playwright_archive.py``, and
    crash recovery by the ``RecoverableConformance`` binding. This
    conformance binding pins the shared ``Transport`` protocol
    surface — lifecycle, ``acquire`` stability/freshness, ``resolve``, and
    archive streaming — over the real engine.

    ``subject`` serves a minimal no-subresource page (a plain ``resolve``
    produces no incidentals, so no FK surprises) and inserts the ``requests``
    row that ``make_queued`` references; the conformance tests drive
    ``open``/``aclose`` themselves. The archive methods come from
    :class:`PlaywrightArchiveConformance`.
    """

    @override
    @pytest.fixture
    async def subject(
        self,
        require_browser: None,
        memory_session_factory: async_sessionmaker[AsyncSession],
    ) -> AsyncIterator[PlaywrightTransport]:
        html = "<html><body><h1 id='ok'>conformance</h1></body></html>"
        server = await start_app(single_page_app(html))
        self._base_url = server.base_url
        # Insert the FK target row for incidentals; record its id so
        # make_queued references exactly this request row.
        self._request_id = await _insert_request_row(
            memory_session_factory, f"{server.base_url}/page"
        )
        transport = PlaywrightTransport(
            _Scraper(),
            headless=True,
            db=_sql_manager(memory_session_factory),
        )
        try:
            yield transport
        finally:
            # The conformance tests drive open()/aclose() themselves, but a
            # failure between them would skip their aclose() and leak the live
            # browser (camoufox would then deadlock the profile lock for the
            # next test). aclose() is idempotent, so guarantee teardown here.
            await transport.aclose()
            await server.runner.cleanup()

    @override
    def make_queued(self, *, request_id: int | None = None) -> QueuedRequest:
        rid = self._request_id if request_id is None else request_id
        return QueuedRequest(
            request=_request_for(f"{self._base_url}/page"),
            request_id=rid,
        )


# --- Playwright + rate-limiter gate --------------------------------------


@dataclass
class _RecordingQueue:
    """Single-pass queue keyed by request id (the worker drains it once)."""

    items: list[tuple[int, Request, int | None, bool]] = field(
        default_factory=list
    )

    async def get_next_request(
        self,
    ) -> tuple[int, Request, int | None, bool] | None:
        if not self.items:
            return None
        self._in_flight += 1
        return self.items.pop(0)

    async def seconds_until_next_pending(self) -> float | None:
        return None

    async def restamp_request_start(self, request_id: int) -> None:
        return None

    _in_flight: int = 0

    @property
    def in_flight_count(self) -> int:
        return self._in_flight

    def request_done(self) -> None:
        self._in_flight -= 1


@dataclass
class _RecordingExecutor:
    """Step that records completed request ids."""

    completed: list[int] = field(default_factory=list)

    async def complete_request(
        self,
        request_id: int,
        response: Response,
        request: Request,
        step_name: str,
        **_: Any,
    ) -> None:
        self.completed.append(request_id)


@dataclass
class _RecordingStorage:
    """Storage that records failures (none expected on the happy path)."""

    failed: list[tuple[int, str]] = field(default_factory=list)

    async def handle_retry(self, request_id: int, error: Exception) -> None:
        return None

    async def mark_request_failed(
        self, request_id: int, error_message: str
    ) -> None:
        self.failed.append((request_id, error_message))

    async def mark_request_completed(self, request_id: int) -> None:
        return None


def _pool_worker(
    *,
    queue: Any,
    transport: PlaywrightTransport,
    rate_limiter: Any,
    executor: Any,
    storage: Any,
) -> PoolWorker:
    # ``queue``/``rate_limiter``/``executor``/``storage`` take the duck-typed
    # recording fakes above, which are not subclasses of the real classes.
    # ``rate_limiter`` gates the default lane; the "none" lane never
    # throttles, as in a real run.
    return PoolWorker(
        0,
        RunCollaborators(
            scraper=_Scraper(),
            transport=transport,
            queue=queue,
            storage=storage,
            executor=executor,
            error_sink=RowOnlyErrorSink(storage),
            rate_limiters=RateLimiters(
                {
                    DEFAULT_RATE_LIMIT: rate_limiter,
                    NO_RATE_LIMIT: NoopRateLimiter(),
                }
            ),
        ),
    )


async def test_pool_worker_gates_each_playwright_resolve(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """The worker consults the limiter once per default-lane Playwright resolve."""
    html = "<html><body><h1 id='ok'>gated</h1></body></html>"

    async def handler(_request: web.Request) -> web.Response:
        return web.Response(status=200, body=html, content_type="text/html")

    app = web.Application()
    app.router.add_get("/page", handler)
    server = await start_app(app)
    try:
        sf = memory_session_factory
        n = 3
        items: list[tuple[int, Request, int | None, bool]] = []
        for i in range(n):
            url = f"{server.base_url}/page?i={i}"
            rid = await _insert_request_row(sf, url)
            items.append((rid, _request_for(url), None, False))

        limiter = TrackingRateLimiter()
        executor = _RecordingExecutor()
        storage = _RecordingStorage()
        worker = _pool_worker(
            queue=_RecordingQueue(items=items),
            transport=nav_transport,
            rate_limiter=limiter,
            executor=executor,
            storage=storage,
        )

        await worker.run()

        assert storage.failed == []
        assert len(executor.completed) == n  # all resolved + completed
        # Gate consulted exactly once per request; it is the default lane's
        # limiter, so every request went through the default lane.
        assert limiter.gate_calls == n
    finally:
        await server.runner.cleanup()


async def test_pool_worker_none_lane_skips_token_acquire(
    nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``rate_limit="none"`` requests never reach the default lane's limiter.

    The default lane is a real ``CappedPaceLimiter``; the worker routes the
    request to the "none" lane's ``NoopRateLimiter`` instead. A spy on the
    default lane's ``reserve`` proves it never took a turn, while the
    Playwright resolve still runs to completion.
    """
    default_lane = CappedPaceLimiter(1.0)
    turns: list[str] = []
    monkeypatch.setattr(
        default_lane, "_reserve", lambda: turns.append("default")
    )

    html = "<html><body><h1 id='ok'>bypassed</h1></body></html>"

    async def handler(_request: web.Request) -> web.Response:
        return web.Response(status=200, body=html, content_type="text/html")

    app = web.Application()
    app.router.add_get("/page", handler)
    server = await start_app(app)
    try:
        sf = memory_session_factory
        n = 3
        items: list[tuple[int, Request, int | None, bool]] = []
        for i in range(n):
            url = f"{server.base_url}/page?i={i}"
            rid = await _insert_request_row(sf, url)
            request = Request(
                request=HTTPRequestParams(method=HttpMethod.GET, url=url),
                step="parse",
                rate_limit="none",
            )
            items.append((rid, request, None, False))

        executor = _RecordingExecutor()
        storage = _RecordingStorage()
        worker = _pool_worker(
            queue=_RecordingQueue(items=items),
            transport=nav_transport,
            rate_limiter=default_lane,
            executor=executor,
            storage=storage,
        )

        await worker.run()

        assert storage.failed == []
        assert len(executor.completed) == n
        # "none"-lane requests never took a default-lane turn.
        assert turns == []
    finally:
        await server.runner.cleanup()


# --- Classification conformance over a real browser ------------------------


class TestPlaywrightTransportClassification(ClassificationConformance):
    """Status classification over a real chromium navigation.

    The classifier sees what the browser can surface — the navigation status
    (``page.goto``'s response), the DOM snapshot as the body, and synthesized
    headers — so this binding pins that a non-200 navigation actually reaches
    the scraper's classifier. The sharpest regression this guards: a
    speculative probe landing on an error page must raise
    ``SpeculationHTTPFailure``, or speculation over a browser transport never
    records a failure and probes forever.
    """

    # Bound by the autouse ``_bind_env`` fixture before every test.
    _sf: async_sessionmaker[AsyncSession]

    @pytest.fixture(autouse=True)
    async def _bind_env(
        self,
        require_browser: None,
        memory_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._sf = memory_session_factory

    @override
    async def classify(
        self,
        scraper: type[BaseScraper[Any]],
        code: int,
        body: bytes,
        *,
        speculative: bool = False,
    ) -> Response:
        server = await start_app(status_app(code, body))
        request_id = await _insert_request_row(
            self._sf, f"{server.base_url}/page"
        )
        transport = PlaywrightTransport(
            scraper(), headless=True, db=_sql_manager(self._sf)
        )
        try:
            await transport.open()
            handle = await transport.acquire(0)
            request = Request(
                request=HTTPRequestParams(
                    method=HttpMethod.GET, url=f"{server.base_url}/page"
                ),
                step="parse",
                is_speculative=speculative,
            )
            return await transport.resolve(
                handle, QueuedRequest(request=request, request_id=request_id)
            )
        finally:
            await transport.aclose()
            await server.runner.cleanup()


def _blockable_page_html(server_base: str) -> str:
    return (
        "<html><head>"
        f"<link rel='stylesheet' href='{server_base}/style.css'>"
        "</head><body>"
        f"<img src='{server_base}/pic.png'>"
        "<div id='ok'>served</div>"
        "</body></html>"
    )


async def _resolve_with_blocking(
    memory_session_factory: async_sessionmaker[AsyncSession],
    blocked: set[str] | None,
) -> tuple[list[str], list[str]]:
    """Serve a page with an image + stylesheet; return (hits, incidental urls).

    ``hits`` is what the *server* actually saw, which is the only proof that a
    request was dropped before the network rather than merely unrecorded.
    """
    hits: list[str] = []

    async def page_handler(_request: web.Request) -> web.Response:
        return web.Response(
            status=200,
            body=_blockable_page_html(server.base_url),
            content_type="text/html",
        )

    async def css_handler(_request: web.Request) -> web.Response:
        hits.append("/style.css")
        return web.Response(
            status=200, body="#ok{color:red}", content_type="text/css"
        )

    async def png_handler(_request: web.Request) -> web.Response:
        hits.append("/pic.png")
        # A PNG signature is enough; only the request matters.
        return web.Response(
            status=200, body=b"\x89PNG\r\n\x1a\n", content_type="image/png"
        )

    app = web.Application()
    app.router.add_get("/page", page_handler)
    app.router.add_get("/style.css", css_handler)
    app.router.add_get("/pic.png", png_handler)
    server = await start_app(app)

    transport = PlaywrightTransport(
        _Scraper(),
        headless=True,
        blocked_resource_types=blocked,
        db=_sql_manager(memory_session_factory),
    )
    await transport.open()
    try:
        handle = await transport.acquire(0)
        url = f"{server.base_url}/page"
        rid = await _insert_request_row(memory_session_factory, url)
        queued = QueuedRequest(request=_request_for(url), request_id=rid)
        await transport.resolve(handle, queued)
        incidentals = [i.url for i in handle.incidental_requests]
        return hits, incidentals
    finally:
        await transport.aclose()
        await server.runner.cleanup()


async def test_blocked_resource_types_never_reach_the_network(
    require_browser: None,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Images are aborted pre-flight; stylesheets still load (visibility)."""

    hits, incidentals = await _resolve_with_blocking(
        memory_session_factory,
        blocked=None,  # default: image/media/font
    )

    # The server never saw the image at all.
    assert "/pic.png" not in hits
    # Stylesheets must keep loading: state="visible" waits resolve against
    # computed layout, so blocking CSS would break selector await conditions.
    assert "/style.css" in hits
    # And a blocked request leaves no half-written incidental row behind.
    assert not any(u.endswith("/pic.png") for u in incidentals)
    assert any(u.endswith("/style.css") for u in incidentals)


async def test_empty_blocked_resource_types_restores_fetching(
    require_browser: None,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """The single switch: an empty set fetches blocked types again."""

    hits, incidentals = await _resolve_with_blocking(
        memory_session_factory, blocked=set()
    )

    assert "/pic.png" in hits
    assert any(u.endswith("/pic.png") for u in incidentals)


async def test_page_recycled_after_configured_uses(
    require_browser: None,
    memory_session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The worker's page is rebuilt once it has been reused N times.

    ``uses`` counts reuses, so a page recycled at N has served N + 1 requests;
    the log line has to report that, not N.
    """

    transport = PlaywrightTransport(
        _Scraper(),
        headless=True,
        page_recycle_after=2,
        db=_sql_manager(memory_session_factory),
    )
    await transport.open()
    try:
        first = await transport.acquire(0)
        assert first.uses == 0
        # Reuses below the threshold keep the same page.
        assert await transport.acquire(0) is first
        assert await transport.acquire(0) is first
        assert first.uses == 2
        # The next acquire crosses it and rebuilds.
        with caplog.at_level("INFO", logger=PlaywrightTransport.__module__):
            recycled = await transport.acquire(0)
        assert recycled is not first
        assert recycled.uses == 0
        assert first.page.is_closed()
        assert "recycled after 3 requests (2 reuses)" in caplog.text
    finally:
        await transport.aclose()


async def test_page_recycling_preserves_session_cookies(
    require_browser: None,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A recycled page keeps the context's cookies (the ASP.NET session).

    Recycling would be unusable on a session-backed site if it dropped
    cookies, so this pins the context-vs-page scoping.
    """

    seen_cookies: list[str] = []

    async def set_handler(_request: web.Request) -> web.Response:
        resp = web.Response(
            status=200,
            body="<html><body>set</body></html>",
            content_type="text/html",
        )
        resp.set_cookie("SESSIONID", "abc123")
        return resp

    async def echo_handler(request: web.Request) -> web.Response:
        seen_cookies.append(request.headers.get("Cookie", ""))
        return web.Response(
            status=200,
            body="<html><body>echo</body></html>",
            content_type="text/html",
        )

    app = web.Application()
    app.router.add_get("/set", set_handler)
    app.router.add_get("/echo", echo_handler)
    server = await start_app(app)

    transport = PlaywrightTransport(
        _Scraper(),
        headless=True,
        page_recycle_after=1,
        db=_sql_manager(memory_session_factory),
    )
    await transport.open()
    try:
        handle = await transport.acquire(0)
        set_url = f"{server.base_url}/set"
        rid = await _insert_request_row(memory_session_factory, set_url)
        await transport.resolve(
            handle,
            QueuedRequest(request=_request_for(set_url), request_id=rid),
        )

        # Force a rebuild, then navigate again on the fresh page.
        recycled = await transport.acquire(0)
        recycled = await transport.acquire(0)
        assert recycled is not handle

        echo_url = f"{server.base_url}/echo"
        rid2 = await _insert_request_row(memory_session_factory, echo_url)
        await transport.resolve(
            recycled,
            QueuedRequest(request=_request_for(echo_url), request_id=rid2),
        )

        assert any("SESSIONID=abc123" in c for c in seen_cookies), seen_cookies
    finally:
        await transport.aclose()
        await server.runner.cleanup()
