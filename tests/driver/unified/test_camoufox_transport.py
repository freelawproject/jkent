"""Tests for the camoufox engine behind ``PlaywrightTransport``.

Camoufox is selected by a camoufox requirement or an explicit
``browser_type="camoufox"``. Everything else (lifecycle, resolve, crash
recovery, archive) is the Playwright transport tested in
``test_playwright_transport.py``, so this module covers the full
``TransportConformance`` over a REAL camoufox, so every test is marked
``camoufox`` and runs only under ``pytest --camoufox``. The browser-free
engine-selection delta and crash predicate are in
``test_engine_selection.py``, off this module's camoufox xdist group.

As there, a real headless engine, not a stub. The
archive conformance methods drive a real Firefox download, and the via-less
PDF test pins a direct ``application/pdf`` download: the engine's profile
disables pdf.js, so Firefox downloads the file rather than rendering it. The
inline-render archive branch is covered in ``test_playwright_archive.py``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import pytest
from playwright.async_api import Error as PlaywrightError
from typing_extensions import override

from jkent.common.exceptions import TransientKind
from jkent.data_types import (
    HttpMethod,
    HTTPRequestParams,
    Request,
)
from jkent.driver.unified_driver import QueuedRequest
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
)
from tests.driver.unified.test_async_lifecycle_conformance import (
    AsyncLifecycle,
    AsyncLifecycleConformance,
)
from tests.driver.unified.test_playwright_archive import fetch_via_less_pdf
from tests.driver.unified.test_playwright_transport import (
    PlaywrightArchiveConformance,
    _insert_request_row,
    _Scraper,
    _sql_manager,
    _StagingSite,
    check_served_staging_traffic_is_not_the_childs,
    check_staging_serves_sub_requests,
    resolve_refused,
    staging_site,  # noqa: F401 -- a fixture, used by name
)
from tests.driver.unified.test_transport_conformance import (
    ClassificationConformance,
)
from tests.servers import (
    single_page_app,
    start_app,
    status_app,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from jkent.data_types import BaseScraper, Response
    from jkent.driver.database_engine.sql_manager import SQLManager

# Camoufox can only launch one Firefox at a time, so co-locate every test in
# this module on a single xdist worker (honored under --dist loadgroup) — they
# never run concurrently with each other.
pytestmark = [pytest.mark.camoufox, pytest.mark.xdist_group("camoufox")]


def _camoufox_transport(
    scraper: BaseScraper[Any],
    *,
    headless: bool = True,
    db: SQLManager | None = None,
) -> PlaywrightTransport:
    return PlaywrightTransport(
        scraper, browser_type="camoufox", headless=headless, db=db
    )


# --- Real-camoufox conformance -------------------------------------------


class TestCamoufoxLifecycle(AsyncLifecycleConformance):
    """A camoufox transport honors the open -> use -> aclose lifecycle."""

    @override
    @pytest.fixture
    async def subject(self) -> AsyncIterator[PlaywrightTransport]:
        # Yield + aclose in teardown: the base suite's
        # ``test_open_awaits_to_none`` opens without closing, which for camoufox
        # would leave a Firefox holding the single-instance profile lock and
        # deadlock the next camoufox test. The teardown guarantees cleanup.
        transport = _camoufox_transport(_Scraper(), headless=True)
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


class TestCamoufoxConformance(PlaywrightArchiveConformance):
    """Run the shared ``Transport`` contract against a real camoufox engine."""

    @override
    @pytest.fixture
    async def subject(
        self,
        memory_session_factory: async_sessionmaker[AsyncSession],
    ) -> AsyncIterator[PlaywrightTransport]:
        html = "<html><body><p>camoufox conformance</p></body></html>"
        server = await start_app(single_page_app(html))
        self._url = f"{server.base_url}/page"
        self._request_id = await _insert_request_row(
            memory_session_factory, self._url
        )
        transport = _camoufox_transport(
            _Scraper(),
            headless=True,
            db=_sql_manager(memory_session_factory),
        )
        try:
            yield transport
        finally:
            # The conformance tests drive open()/aclose() themselves, but a
            # failure between them would skip their aclose() and leak the live
            # browser, deadlocking the profile lock for the next camoufox test.
            # aclose() is idempotent, so guarantee teardown here.
            await transport.aclose()
            await server.runner.cleanup()

    @override
    def make_queued(self, *, request_id: int | None = None) -> QueuedRequest:
        return QueuedRequest(
            request=Request(
                request=HTTPRequestParams(
                    method=HttpMethod.GET,
                    url=self._url,
                ),
                step="parse",
            ),
            request_id=request_id
            if request_id is not None
            else self._request_id,
        )


class TestCamoufoxClassification(ClassificationConformance):
    """Status classification over a real camoufox/firefox navigation.

    The classification logic is the Playwright transport's; what this binding pins is the engine half —
    firefox surfacing non-200 navigation statuses into ``resolve`` the same
    way chromium does.
    """

    # Bound by the autouse ``_bind_env`` fixture before every test.
    _sf: async_sessionmaker[AsyncSession]

    @pytest.fixture(autouse=True)
    async def _bind_env(
        self,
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
        transport = _camoufox_transport(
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


async def test_via_less_pdf_is_archived_not_displayed() -> None:
    """A via-less ``application/pdf`` archive is the file's bytes on Firefox.

    The engine's profile disables pdf.js, so the navigation is a download,
    not an inline render; the inline branch is covered in
    ``test_playwright_archive.py``."""
    transport = _camoufox_transport(_Scraper(), headless=True)
    await transport.open()
    try:
        await fetch_via_less_pdf(transport)
    finally:
        await transport.aclose()


async def test_connection_refused_is_a_network_transient(
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Firefox words a refused navigation ``NS_ERROR_CONNECTION_REFUSED``,
    not Chromium's ``net::ERR_*``; it is retried all the same."""
    transport = _camoufox_transport(
        _Scraper(), headless=True, db=_sql_manager(memory_session_factory)
    )
    await transport.open()
    try:
        exc = await resolve_refused(transport, memory_session_factory)
    finally:
        await transport.aclose()
    assert exc.kind is TransientKind.NETWORK
    assert isinstance(exc.__cause__, PlaywrightError)


# --- Staging from stored incidentals ---------------------------------------
#
# Firefox's route layer is not Chromium's: the same staging checks, over a
# real camoufox.


@pytest.fixture
async def camoufox_nav_transport(
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[PlaywrightTransport]:
    transport = _camoufox_transport(
        _Scraper(), db=_sql_manager(memory_session_factory)
    )
    await transport.open()
    try:
        yield transport
    finally:
        await transport.aclose()


async def test_camoufox_staging_serves_sub_requests(
    camoufox_nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    staging_site: _StagingSite,  # noqa: F811
) -> None:
    await check_staging_serves_sub_requests(
        camoufox_nav_transport, memory_session_factory, staging_site
    )


async def test_camoufox_served_staging_traffic_is_not_the_childs(
    camoufox_nav_transport: PlaywrightTransport,
    memory_session_factory: async_sessionmaker[AsyncSession],
    staging_site: _StagingSite,  # noqa: F811
) -> None:
    await check_served_staging_traffic_is_not_the_childs(
        camoufox_nav_transport, memory_session_factory, staging_site
    )
