"""The per-run harness: one event loop, one set of transports, the oracle.

Launching a browser per Hypothesis example is too slow (the repo's other
generative rigs avoid browsers for exactly this reason). So this harness opens
everything *once* — the echo server, an in-process DB, the HTTP transport, the
chromium (+ camoufox) transports, and the oracle browser (see the package
docstring for what it can and cannot vouch for) — and reuses them across every example, driven from a single persistent loop via
``loop.run_until_complete`` (the ``test_transport_registry_machine`` pattern,
since Hypothesis does not compose with pytest-asyncio).

:meth:`Harness.run_case` is the heart: it turns one :class:`FormCase` into a
single ``Form.submit(...)`` request (the production path: parse the rendered
HTML with ``find_form``, then ``submit`` with the case's overrides), then drives
that one request through every transport plus the browser oracle and returns
each side's canonical submission for comparison.

Every transport opened and the oracle must launch: a launch failure fails
``open`` rather than shrinking the comparison. The camoufox transport is
opened only when asked for (``pytest --camoufox``); whether to run at all is
the test module's call, gated on chromium being launchable here.
"""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from aiohttp import web
from lxml import html as lxml_html
from playwright.async_api import async_playwright

from jkent.common.page_element import PageElement
from jkent.data_types import (
    BaseScraper,
    Request,
    Selector,
)
from jkent.driver.database_engine.database import init_database
from jkent.driver.database_engine.sql_manager import SQLManager
from jkent.driver.unified_driver.persistence import RequestQueue
from jkent.driver.unified_driver.transport import (
    HandleT,
    QueuedRequest,
    Transport,
)
from jkent.driver.unified_driver.transport.httpx_transport import (
    HttpxTransport,
)
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
)
from tests.db_staging import insert_staged_parent
from tests.form_conformance.echo_server import (
    ORACLE,
    Canonical,
    create_app,
    extract_echo,
)
from tests.form_conformance.model import CHECKBOXES
from tests.servers import StartedServer, start_app

if TYPE_CHECKING:
    import asyncio

    from playwright.async_api import Browser, BrowserContext, Playwright
    from sqlalchemy.ext.asyncio import (
        AsyncEngine,
        AsyncSession,
        async_sessionmaker,
    )

    from tests.form_conformance.model import FormCase

# Base URL used only to resolve the parsed form's base; the form action is
# absolute (the echo endpoint), so this is cosmetic.
_PARSE_BASE = "https://staged.example"


class _Scraper(BaseScraper[None]):
    """Minimal scraper: no requirements -> plain chromium/camoufox engines."""


class Harness:
    """Owns the loop-bound resources and runs one :class:`FormCase` at a time."""

    def __init__(
        self, loop: asyncio.AbstractEventLoop, *, camoufox: bool
    ) -> None:
        self._loop = loop
        self._camoufox = camoufox
        self._counter = itertools.count(1)
        self._server: StartedServer | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._engine: AsyncEngine | None = None
        self._oracle_pw: Playwright | None = None
        self._oracle_browser: Browser | None = None
        self._oracle_context: BrowserContext | None = None

        self.base_url: str = ""
        self.app: web.Application | None = None
        self.sql: SQLManager | None = None
        self.sf: async_sessionmaker[AsyncSession] | None = None
        self.queue: RequestQueue | None = None
        self.httpx: HttpxTransport | None = None
        self.chromium: PlaywrightTransport | None = None
        self.firefox: PlaywrightTransport | None = None

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    # --- lifecycle --------------------------------------------------------

    async def open(self) -> None:
        # Echo + oracle-form server.
        self.app = create_app()
        self._server = await start_app(self.app)
        self.base_url = self._server.base_url

        # DB (needed by the Playwright transports to stage the parent form).
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "rig.db"
        engine, sf = await init_database(db_path)
        self._engine, self.sf = engine, sf
        self.sql = SQLManager(engine, sf)
        # The production write/read path: serialize a request into a row and
        # reconstruct it on dequeue. Every transport's request is staged
        # through this round-trip so a fold/encoding regression in the queue
        # surfaces here instead of being bypassed by a hand-built request.
        self.queue = RequestQueue(self.sql)

        # Each transport is assigned before it opens, so ``aclose`` tears
        # down whatever a failed ``open`` left half up.
        self.httpx = HttpxTransport()
        await self.httpx.open()
        self.chromium = PlaywrightTransport(
            _Scraper(), headless=True, browser_type="chromium", db=self.sql
        )
        await self.chromium.open()
        if self._camoufox:
            self.firefox = PlaywrightTransport(
                _Scraper(), headless=True, browser_type="camoufox", db=self.sql
            )
            await self.firefox.open()

        # The oracle browser: raw Playwright chromium, no jkent form code in
        # its path. It submits ``FormCase.oracle_html``, which for ``data=``
        # overrides is the rig's own rendering of the override rules.
        self._oracle_pw = await async_playwright().start()
        self._oracle_browser = await self._oracle_pw.chromium.launch(
            headless=True
        )
        self._oracle_context = await self._oracle_browser.new_context()

    async def _close_oracle(self) -> None:
        for closer in (
            getattr(self._oracle_context, "close", None),
            getattr(self._oracle_browser, "close", None),
            getattr(self._oracle_pw, "stop", None),
        ):
            if closer is not None:
                try:
                    await closer()
                except Exception:
                    pass
        self._oracle_context = None
        self._oracle_browser = None
        self._oracle_pw = None

    async def aclose(self) -> None:
        await self._close_oracle()
        for t in (self.httpx, self.chromium, self.firefox):
            if t is not None:
                try:
                    await t.aclose()
                except Exception:
                    pass
        if self._engine is not None:
            await self._engine.dispose()
        if self._server is not None:
            await self._server.aclose()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()

    # --- execution --------------------------------------------------------

    async def run_case(
        self, case: FormCase
    ) -> tuple[Canonical, list[tuple[str, Canonical | str]]]:
        """Fan one case across the oracle + every transport.

        Returns the oracle's canonical submission and a list of
        ``(transport_name, canonical-or-error-string)`` for each transport.
        """
        action = f"{self.base_url}/echo"
        rendered = case.rendered_html(action)
        # As the queue does on enqueue: the transports see only values.
        request = await self._build_request(
            case, rendered
        ).resolve_deferred_fields()

        oracle = await self._submit_oracle(case, action)

        results: list[tuple[str, Canonical | str]] = []
        httpx = self.httpx
        assert httpx is not None
        results.append(
            ("httpx", await self._resolve(httpx, await self._stage(request)))
        )
        browsers = [("chromium", self.chromium)]
        if self._camoufox:
            browsers.append(("firefox", self.firefox))
        for name, transport in browsers:
            assert transport is not None
            queued = await self._stage_with_parent(rendered, request)
            results.append((name, await self._resolve(transport, queued)))
        return oracle, results

    @staticmethod
    async def _resolve(
        transport: Transport[HandleT], queued: QueuedRequest
    ) -> Canonical | str:
        """Resolve a staged request, capturing failures as a readable marker.

        Only the transport's part is guarded: a fault staging the request is
        the rig's own and raises as itself, rather than being reported as the
        transport's divergence.
        """
        try:
            handle = await transport.acquire(0)
            resp = await transport.resolve(handle, queued)
            return extract_echo(resp.text)
        except Exception as exc:  # surfaced in the diff
            return f"<error: {type(exc).__name__}: {exc}>"

    def _build_request(self, case: FormCase, rendered: str) -> Request:
        """The production path: parse the rendered form, then ``Form.submit``."""
        doc = lxml_html.fromstring(rendered)
        page = PageElement(doc, _PARSE_BASE)
        form = page.find_form(Selector.CSS("#f"), "generated form")
        return form.submit(
            data=case.overrides(),
            submit_selector=(
                Selector.CSS(case.submit_selector)
                if case.explicit_submitter
                else None
            ),
            step="parse",
        )

    async def _submit_oracle(self, case: FormCase, action: str) -> Canonical:
        # Bind to locals: attribute narrowing is invalidated across awaits.
        app = self.app
        context = self._oracle_context
        assert app is not None
        assert context is not None
        app[ORACLE]["html"] = case.oracle_html(action)
        page = await context.new_page()
        try:
            await page.goto(
                f"{self.base_url}/oracle", wait_until="domcontentloaded"
            )
            for selector, value in case.native_fills():
                await page.fill(selector, value)
            for selector, kind, checked in case.native_checks():
                if checked or kind == CHECKBOXES:
                    await page.set_checked(selector, checked)
                else:
                    # A radio can't be unchecked by a click; clearing it is
                    # how a group ends up submitting none of its boxes.
                    await page.eval_on_selector(
                        selector, "(el) => { el.checked = false; }"
                    )
            for selector, values in case.native_selects():
                await page.select_option(selector, values)
            async with page.expect_navigation():
                if case.postback:
                    # What ``__doPostBack`` ends in, once it has set
                    # ``__EVENTTARGET``: no submitter at all.
                    await page.eval_on_selector(
                        f"#{case.FORM_ID}",
                        "(form) => HTMLFormElement.prototype.submit.call(form)",
                    )
                elif not case.has_submit:
                    # Nothing to click: submit the form itself, as a
                    # script does.
                    await page.eval_on_selector(
                        f"#{case.FORM_ID}", "(form) => form.requestSubmit()"
                    )
                elif case.form_hidden:
                    # Nothing in a display:none form can be clicked.
                    await page.eval_on_selector(
                        case.submit_selector,
                        "(btn) => btn.form.requestSubmit(btn)",
                    )
                else:
                    await page.click(case.submit_selector)
            content = await page.content()
        finally:
            await page.close()
        return extract_echo(content)

    async def _stage_with_parent(
        self, rendered: str, request: Request
    ) -> QueuedRequest:
        """Stage ``rendered`` as a completed parent, then ``request`` under it.

        The Playwright transports load the parent's cached body into a tab
        and submit the form from there.
        """
        sf = self.sf
        assert sf is not None
        n = next(self._counter)
        parent_id = await insert_staged_parent(
            sf, url=f"{_PARSE_BASE}/form/{n}", body=rendered.encode()
        )
        return await self._stage(request, parent_id)

    async def _stage(
        self, request: Request, parent_id: int | None = None
    ) -> QueuedRequest:
        """Round-trip a request through the real serialize -> DB -> deserialize.

        Production never hands a transport the in-memory ``Request``: the queue
        serializes it (folding GET ``params`` into the URL, JSON-encoding the
        body), stores it, and reconstructs it on dequeue. Staging every
        transport's request this way means the rig exercises that round-trip
        too, so a fold or body-encoding regression in ``queue.py`` surfaces
        here instead of being masked by a hand-built request. The row is built
        by ``RequestQueue._insert_payload``, the funnel every insert goes
        through, so its round-trip postcondition is checked as well.

        Inserts one ``pending`` row and immediately dequeues it (the parents are
        ``completed`` and never dequeued), so exactly one row is pending when
        :meth:`RequestQueue.get_next_request` runs, and the row dequeued is
        the one inserted. The dequeue is paired with ``request_done`` as a
        worker's is, so the queue's in-flight count does not climb across
        submissions.
        """
        # Bind to locals: attribute narrowing is invalidated across awaits.
        queue = self.queue
        sql = self.sql
        assert queue is not None and sql is not None
        request_data = queue._insert_payload(request)
        # One request is staged per transport, and Hypothesis replays cases:
        # dedup is off, as ``insert_root_request(deduplicate=False)`` has it.
        request_data.deduplication_key = None
        request_data.parent_request_id = parent_id
        inserted = await sql.insert_request(request_data)
        assert inserted.inserted, "staged request collided with an earlier one"
        assert await sql.count_pending_requests() == 1
        dequeued = await queue.get_next_request()
        assert dequeued is not None, "staged request was not dequeued"
        queue.request_done()
        request_id, staged, parent, _preresolved = dequeued
        assert request_id == inserted.request_id
        assert queue.in_flight_count == 0
        return QueuedRequest(
            request=staged, request_id=request_id, parent_request_id=parent
        )
