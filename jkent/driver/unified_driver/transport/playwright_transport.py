"""Playwright transport — engine + per-worker page lifecycle.

Owns browser launch/teardown and per-worker page acquisition. The engine and
browser context are built in ``open`` (wrapping ``engines/``) and torn down in
``aclose``; each worker gets a long-lived :class:`WorkerPage` from ``acquire``,
stable until ``release``.

``resolve`` handles the navigation path. Crash recovery is the
transport-internal ``generation`` / ``should_restart`` / ``restart``
surface: a dead connection
noticed in ``resolve`` poisons the handle and re-maps to ``TransientException``,
and the next ``acquire`` rebuilds the handle, escalating to a single-flight
engine restart when the connection itself is dead. ``resolve_archive``
triggers the download via the request's ``via`` (link click / form submit),
stages the file Playwright hands back, and streams it; ``finish_archiving``
deletes the staged file.

This transport reuses the driver's :class:`SQLManager` for its
execution-time DB needs: reading a parent's cached response to stage a
forked tab, and persisting captured incidental sub-requests against the
navigating request's row id.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar
from urllib.parse import urlsplit

from playwright.async_api import (
    Error as PlaywrightError,
)
from playwright.async_api import (
    TimeoutError as PlaywrightTimeoutError,
)
from typing_extensions import override

from jkent.common.exceptions import (
    InterstitialUnresolved,
    ResolveTimeout,
    ScraperConfigError,
    TransientException,
    TransientKind,
)
from jkent.common.headers import merge_headers
from jkent.common.page_element import ViaFormSubmit, ViaLink
from jkent.common.request import DEFAULT_TIMEOUT_S
from jkent.common.scraper import ProxySetting, resolve_proxy
from jkent.common.serialization import dump_json
from jkent.data_types import (
    HttpMethod,
    Response,
    WaitForLoadState,
    WaitForSelector,
    WaitForTimeout,
    WaitForURL,
)
from jkent.driver.browser_engine.engines import (
    BrowserEngine,
    CamoufoxEngine,
    PlaywrightEngine,
)
from jkent.driver.browser_engine.worker_page import (
    CachedResponse,
    SubRequestLookup,
    WorkerPage,
    serve_cached_parent,
)
from jkent.driver.unified_driver.interstitials import (
    InterstitialHandler,
    handlers_for,
)
from jkent.driver.unified_driver.requirements import ResolvedRequirements
from jkent.driver.unified_driver.transport import (
    FileArchiveStream,
    Transport,
)
from jkent.driver.via_actions import (
    execute_via_navigation,
    prepare_form_submit,
    wait_for_required_element,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from playwright.async_api import (
        BrowserContext,
        Download,
        Frame,
        Page,
        Route,
    )
    from playwright.async_api import (
        Request as PlaywrightRequest,
    )
    from playwright.async_api import (
        Response as PlaywrightResponse,
    )

    from jkent.data_types import (
        BaseScraper,
        DriverRequirement,
        HTTPRequestParams,
        Request,
        TimeoutType,
    )
    from jkent.driver.browser_engine.browser_profile import BrowserProfile
    from jkent.driver.database_engine.sql_manager import SQLManager
    from jkent.driver.unified_driver.transport import (
        ArchiveStream,
        AwaitCondition,
        QueuedRequest,
    )

T = TypeVar("T")

logger = logging.getLogger(__name__)

#: Incidental resource types fetched but never stored.
_EXCLUDED_RESOURCE_TYPES = frozenset({"image", "media", "font"})

#: Plain Playwright only; Camoufox runs with ``no_viewport`` so its
#: fingerprinted screen size stands.
_VIEWPORT = {"width": 1280, "height": 720}


#: Selector states that pass when the element is simply absent, so a wait on
#: them proves nothing about the current document having loaded.
_VACUOUS_SELECTOR_STATES = frozenset({"hidden", "detached"})


def _asserts_real_content(conditions: Sequence[AwaitCondition]) -> bool:
    """Whether an await list actually proves the scraper's content arrived.

    Only a *positive* condition does: a selector that must be attached or
    visible. A ``hidden``/``detached`` selector wait passes against a
    document that never had the element, every load state a real page
    reaches an interstitial reaches too, and a challenge is served at the
    requested (or destination) URL, so a URL wait passes against it — so a
    list made only of those is satisfied by a Cloudflare challenge and cannot
    be raced against an interstitial handler.

    Pure and side-effect-free; see :meth:`PlaywrightTransport._race_await_lists`
    for what a false verdict changes.

    Args:
        conditions: The step's await list.

    Returns:
        Whether at least one condition is positive.
    """
    return any(
        isinstance(c, WaitForSelector)
        and c.state not in _VACUOUS_SELECTOR_STATES
        for c in conditions
    )


#: Content types a main-frame navigation answers with when it lands on a
#: page rather than a file the browser renders inline.
_PAGE_CONTENT_TYPES = ("text/html", "application/xhtml+xml")


def _is_inline_file(resp: PlaywrightResponse, main_frame: Frame) -> bool:
    """Whether ``resp`` may be the file an inline render is showing.

    Any main-frame navigation that is not answered with a page: a browser
    renders PDF, text, JSON, XML and images in place, at whatever URL. Also,
    anywhere on the page, a PDF content type or a ``.pdf``/``.doc``/``.docx``
    path, which catches a file served mislabelled as HTML. An HTML page is
    never the file by type alone: a login or error page stays a failed
    archive rather than being saved as one.

    Args:
        resp: The response to classify.
        main_frame: The page's main frame.

    Returns:
        Whether ``resp`` may be the inline-rendered file.
    """
    ctype = (resp.headers or {}).get("content-type", "").lower()
    path = resp.url.split("?", 1)[0].lower()
    if "pdf" in ctype or path.endswith((".pdf", ".doc", ".docx")):
        return True
    return (
        resp.frame == main_frame
        and resp.request.is_navigation_request()
        and not ctype.startswith(_PAGE_CONTENT_TYPES)
    )


#: The port a browser leaves out of a URL, by scheme.
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin_pattern(url: str) -> re.Pattern[str]:
    """Match the URLs on ``url``'s origin, spelled as a browser spells them.

    A browser lowercases the scheme and host and drops a default port; a
    regex, unlike a callable, is matched without a round trip to Python for
    every other URL.

    Args:
        url: A URL on the origin to match.

    Returns:
        A pattern matching every URL on that origin and no other.
    """
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if parts.port is not None and parts.port != _DEFAULT_PORTS.get(scheme):
        host = f"{host}:{parts.port}"
    return re.compile(f"^{re.escape(f'{scheme}://{host}')}/")


def _is_download_abort(exc: PlaywrightError) -> bool:
    """Whether ``exc`` is a goto the browser abandoned for a download.

    Args:
        exc: The Playwright error to classify.

    Returns:
        Whether it names a download-triggered navigation abort.
    """
    message = str(exc)
    return any(
        marker in message
        for marker in (
            "Download is starting",
            "net::ERR_ABORTED",
            "NS_BINDING_ABORTED",
        )
    )


def _is_plain_get(params: HTTPRequestParams) -> bool:
    """Whether a bare ``goto`` to ``params.url`` sends this request as built.

    A navigation is a GET with no body; anything else needs a page to submit
    it from (a via on a staged parent). An empty ``json`` value (``{}``,
    ``[]``, ``0``) is still a body, which the HTTP transport sends.

    Args:
        params: The request to check.

    Returns:
        Whether it is a GET with no ``data`` or ``json`` body.
    """
    return (
        params.method is HttpMethod.GET
        and not params.data
        and params.json is None
    )


def _not_navigable(
    params: HTTPRequestParams, what: str, why: str = "has no via"
) -> str:
    """The error for a ``what`` that is not a plain GET but can only navigate.

    Args:
        params: The request a navigation cannot send.
        what: What the request is, to open the message.
        why: Why the browser can only navigate to it.

    Returns:
        The :class:`ScraperConfigError` message.
    """
    return (
        f"{what} for {params.url} {why}, so the browser can only "
        "navigate to it: it must be a GET with no body "
        f"(got {params.method.value})"
    )


#: Why a via request whose parent has nothing to stage is retried.
_PARENT_NOT_STAGED = "parent has no stored response to stage"


#: Browser error codes for a request the network failed: refused, reset or
#: hung up, timed out, unresolvable, cut short: the equivalents of the
#: ``TransportError`` the HTTP transport retries as ``NETWORK``. Messages
#: read ``net::ERR_CONNECTION_REFUSED at <url>`` (Chromium) and a bare
#: ``NS_ERROR_CONNECTION_REFUSED`` (Firefox, camoufox). Deliberately absent:
#: certificate and TLS failures (``net::ERR_CERT_*``, ``SSL_ERROR_*``), a URL
#: or scheme the browser cannot fetch, and aborts (``net::ERR_ABORTED``,
#: ``NS_BINDING_ABORTED``), which the download and via paths classify.
_NETWORK_ERROR_CODES = frozenset(
    {
        "net::ERR_ADDRESS_UNREACHABLE",
        "net::ERR_CONNECTION_ABORTED",
        "net::ERR_CONNECTION_CLOSED",
        "net::ERR_CONNECTION_FAILED",
        "net::ERR_CONNECTION_REFUSED",
        "net::ERR_CONNECTION_RESET",
        "net::ERR_CONNECTION_TIMED_OUT",
        "net::ERR_CONTENT_LENGTH_MISMATCH",
        "net::ERR_EMPTY_RESPONSE",
        "net::ERR_INCOMPLETE_CHUNKED_ENCODING",
        "net::ERR_INTERNET_DISCONNECTED",
        "net::ERR_NAME_NOT_RESOLVED",
        "net::ERR_NAME_RESOLUTION_FAILED",
        "net::ERR_NETWORK_CHANGED",
        "net::ERR_PROXY_CONNECTION_FAILED",
        "net::ERR_TIMED_OUT",
        "NS_ERROR_CONNECTION_REFUSED",
        "NS_ERROR_NET_INTERRUPT",
        "NS_ERROR_NET_PARTIAL_TRANSFER",
        "NS_ERROR_NET_RESET",
        "NS_ERROR_NET_TIMEOUT",
        "NS_ERROR_OFFLINE",
        "NS_ERROR_PROXY_CONNECTION_REFUSED",
        "NS_ERROR_UNKNOWN_HOST",
        "NS_ERROR_UNKNOWN_PROXY_HOST",
    }
)

_ERROR_CODE_RE = re.compile(r"\b(?:net::ERR|NS_ERROR)_[A-Z_]+")


def _is_network_error(exc: PlaywrightError) -> bool:
    """Whether ``exc`` is a navigation the network failed.

    Args:
        exc: The Playwright error to classify.

    Returns:
        Whether it names a code in :data:`_NETWORK_ERROR_CODES`.
    """
    return any(
        code in _NETWORK_ERROR_CODES
        for code in _ERROR_CODE_RE.findall(str(exc))
    )


class PlaywrightTransport(Transport[WorkerPage]):
    """A :class:`~jkent.driver.unified_driver.transport.Transport` over a browser.

    Owns its crash recovery (``generation`` / ``should_restart`` /
    ``restart``), the transport-internal surface its ``acquire`` drives; an archive download is staged to a temp file and streamed via the
    shared :class:`FileArchiveStream`, whose temp file ``finish_archiving``
    deletes.
    """

    #: A live page fires sub-requests, and this transport records them
    #: against the navigation's request id — so ``incidental=`` steps work.
    captures_incidentals: ClassVar[bool] = True

    def __init__(
        self,
        scraper: BaseScraper[Any],
        *,
        browser_type: str | None = None,
        headless: bool | None = None,
        browser_profile: BrowserProfile | None = None,
        proxy: str | ProxySetting | None = None,
        blocked_resource_types: set[str] | None = None,
        page_recycle_after: int | None = 500,
        db: SQLManager | None = None,
        timeout: float | None = None,
        headed_for: tuple[DriverRequirement, ...] = (),
    ) -> None:
        """Build the transport; the browser comes up in :meth:`open`.

        Args:
            scraper: The scraper whose classifier and requirements this
                transport honours.
            browser_type: Explicit browser override; wins over the
                requirement-selected one (see
                :meth:`ResolvedRequirements.engine_for`).
            headless: Whether to launch without a visible window;
                ``None`` leaves it to the profile, then headless.
            browser_profile: Profile supplying defaults and persistent state.
            proxy: Proxy URL or :class:`ProxySetting`, over the scraper's
                ``proxy``; ``None`` defers to it (see
                :func:`~jkent.common.scraper.resolve_proxy`).
            blocked_resource_types: Resource types aborted before they
                reach the network.
            page_recycle_after: Requests a page serves before it is
                recycled; ``None`` never recycles.
            db: The run database, shared with the run — parent staging and
                incidental persistence need it.
            timeout: What a request without its own timeout waits, on every
                wait this transport performs.
            headed_for: Requirements that need a headed browser: the engine
                defaults headed, and a headless that still resolves (from
                ``headless`` or the profile) raises here, before anything
                launches. :func:`~jkent.driver.unified_driver.bootstrap.build_transport`
                passes the scraper's; a transport built directly is
                unchecked unless given them.

        Raises:
            ScraperConfigError: ``headed_for`` is set and the browser would
                still launch headless.
        """  # noqa: DOC502 -- raised by the engine's constructor
        self._scraper = scraper
        # What a request without its own timeout waits, on every wait this
        # transport performs (navigation, via click, download, await).
        self._timeout = DEFAULT_TIMEOUT_S if timeout is None else timeout
        # Baseline headers for every request, sent to its own origin — the
        # same merge httpx does, so a browser scraper's wire headers match
        # its HTTP twin's.
        self._default_headers = dict(
            getattr(scraper, "default_headers", None) or {}
        )
        # Execution-time DB handle (parent-response reads + incidental writes).
        # Optional so B1's lifecycle tests construct without a DB; resolve
        # raises if invoked without one.
        self._db: SQLManager | None = db
        self._browser_type = browser_type
        self._headless = headless
        self._headed_for = headed_for
        self._browser_profile = browser_profile
        # The run's proxy, else the scraper's, else the environment's: the
        # rule HttpxTransport follows too.
        self._proxy = resolve_proxy(proxy, scraper)
        # Request-time blocking. These types are already never stored, so on
        # a content scraper the fetch buys nothing but latency: the page's
        # sub-resources are re-fetched for every cached-parent re-stage, which
        # on a WebForms site is most of the per-request network time. Pass an
        # empty set to fetch them again — that is the whole switch. Scrapers
        # that need pixels (an image CAPTCHA challenge, a rendered document)
        # must do so, since blocking is otherwise invisible to them.
        self._blocked_resource_types = (
            {"image", "media", "font"}
            if blocked_resource_types is None
            else blocked_resource_types
        )
        # Rebuild a worker's page once it has been reused N times (so after
        # N + 1 requests). A page reused for a whole run accumulates
        # per-navigation network state that never drains
        # (reset_for_reuse only navigates to about:blank), and per-request
        # latency climbs with it — measurably, and identically across runs.
        # Cookies live on the *context*, so a recycled page keeps the session;
        # only the accumulated state is dropped. None disables recycling.
        self._page_recycle_after = page_recycle_after
        # The one resolved answer for this scraper: engine choice and the
        # interstitial handlers to wire. Built once — the handlers are this
        # transport's own (they carry per-browser state), not shared
        # module-level singletons.
        self._requirements = ResolvedRequirements.of(scraper)
        self._interstitial_handlers: list[InterstitialHandler] = handlers_for(
            self._requirements.interstitials
        )
        # Set by open(); cleared by aclose().
        self._engine: BrowserEngine | None = None
        self._engine_cm: AbstractAsyncContextManager[BrowserContext] | None = (
            None
        )
        self._context: BrowserContext | None = None
        self._handles: dict[int, WorkerPage] = {}
        # Crash recovery: single-flight engine restart guarded by a
        # generation. The lock serializes racing restarts; the generation
        # lets losers of the race detect a rebuild already happened.
        self._generation = 0
        self._restart_lock = asyncio.Lock()
        if headed_for:
            # Fail at selection rather than open(): building an engine
            # launches nothing, and its constructor resolves the headless.
            self._build_engine()

    @property
    @override
    def timeout(self) -> float:
        """Seconds a request without its own ``timeout`` waits."""
        return self._timeout

    @override
    def bind_run_db(self, db: SQLManager) -> None:
        """Adopt the run's database unless one was supplied at construction.

        The run calls this before :meth:`open`, so a transport built without
        ``db=`` (the bootstrapper's) writes through the run's own manager:
        every SQLite writer on the file must share one. A ``db=`` given at
        construction is kept.
        """
        if self._db is None:
            self._db = db

    async def open(self) -> None:
        """Select + launch the engine and bring up a live browser context."""
        engine = self._build_engine()
        # The engine exposes its lifecycle as an async context manager;
        # drive it imperatively so open/aclose own enter/exit.
        cm = engine.acquire()
        context = await cm.__aenter__()
        self._engine = engine
        self._engine_cm = cm
        self._context = context

    async def aclose(self) -> None:
        """Close every worker page, then tear the context + engine down."""
        for handle in self._handles.values():
            # A page may already be dead at shutdown (browser crash, Ctrl-C);
            # swallow per-handle close errors so engine teardown below always
            # runs and the browser process isn't leaked.
            with contextlib.suppress(Exception):
                await handle.close()
        self._handles.clear()
        # Forgotten before the exit runs: a teardown that raises has still
        # consumed the context manager, and a second aclose must not re-exit
        # it.
        cm, self._engine_cm = self._engine_cm, None
        self._engine = None
        self._context = None
        if cm is not None:
            # Context + browser + playwright teardown is owned by acquire().
            await cm.__aexit__(None, None, None)

    async def acquire(self, worker_id: int) -> WorkerPage:
        """Get-or-create the worker's long-lived page, stable until release.

        Args:
            worker_id: The worker asking for a page.

        Returns:
            That worker's page handle.
        """
        handle = self._handles.get(worker_id)
        if handle is not None and handle.page.is_closed():
            self._handles.pop(worker_id)
            handle = None
        if (
            handle is not None
            and self._page_recycle_after is not None
            and handle.uses >= self._page_recycle_after
        ):
            # ``uses`` counts reuses; the page's first request came before any.
            logger.info(
                "Worker %d page recycled after %d requests (%d reuses)",
                worker_id,
                handle.uses + 1,
                handle.uses,
            )
            await self._poison_handle(handle)
            handle = None
        if handle is not None:
            try:
                await handle.reset_for_reuse()
                return handle
            except Exception as exc:
                # A reused page that won't reset is worthless whatever the
                # cause — a dead connection, or a navigation race left by the
                # prior request (a slow/timed-out goto keeps navigating in the
                # browser after raising, so the reset's about:blank goto gets
                # "interrupted by another navigation" / NS_BINDING_ABORTED).
                # Discard it and build a fresh page instead of failing the
                # request; _new_page() escalates to a single-flight engine
                # restart when the connection itself is dead.
                logger.warning(
                    "Worker %d page failed reset_for_reuse (%s); "
                    "rebuilding page",
                    worker_id,
                    exc,
                )
                await self._poison_handle(handle)
        page = await self._new_page()
        handle = WorkerPage(
            page,
            _EXCLUDED_RESOURCE_TYPES,
            self._blocked_resource_types,
        )
        await handle.install_request_blocking()
        self._handles[worker_id] = handle
        return handle

    async def _new_page(self) -> Page:
        """Open a page; escalate a dead-connection to a single-flight restart.

        A live engine but closed page just builds a fresh page. A dead
        connection escalates to :meth:`restart` (one engine rebuild across
        racing workers, guarded by the generation) and retries ``new_page``
        once. Any failure in the restart path surfaces as
        ``TransientException`` so the worker retries instead of failing hard.

        Returns:
            The new page.

        Raises:
            TransientException: If the restart path failed, so the worker
                retries instead of failing hard.
        """
        # Sampled before the attempt: a racer may restart while this
        # new_page is still failing, and the generation read afterwards
        # would name the fresh browser as the dead one.
        seen_generation = self.generation
        try:
            return await self._require_context().new_page()
        except Exception as exc:
            if not self.should_restart(exc):
                raise
        # The connection is dead. Rebuild the engine once (single-flight),
        # then retry on the freshly-restarted context. A relaunch that fails
        # (a launch timeout, a browser that dies on start) is the same crash.
        try:
            await self.restart(seen_generation)
            return await self._require_context().new_page()
        except TransientException:
            raise
        except Exception as exc:
            raise TransientException(
                f"Browser restart failed: {exc}",
                kind=TransientKind.BROWSER_CRASH,
            ) from exc

    async def release(self, worker_id: int) -> None:
        """Close + drop the worker's page; the next acquire makes a fresh one."""
        handle = self._handles.pop(worker_id, None)
        if handle is not None:
            await handle.close()

    async def resolve(
        self,
        handle: WorkerPage,
        queued: QueuedRequest,
        await_conditions: Sequence[AwaitCondition] = (),
    ) -> Response:
        """Navigate, await conditions, snapshot, persist incidentals.

        Args:
            handle: The worker's page handle.
            queued: The leased request.
            await_conditions: Conditions the step's ``await_list`` declares.

        Returns:
            The navigated document's response.

        Raises:
            RuntimeError: If the transport was constructed without a DB.
        """
        if self._db is None:
            raise RuntimeError(
                "PlaywrightTransport.resolve requires a DB reference; "
                "construct with db=..."
            )
        return await self._crash_guard(
            handle,
            "resolve",
            self._resolve(handle, queued, await_conditions),
            url=queued.request.request.url,
            timeout_kind=TransientKind.NAVIGATION,
        )

    async def _crash_guard(
        self,
        handle: WorkerPage,
        operation: str,
        work: Awaitable[T],
        *,
        url: str,
        timeout_kind: TransientKind,
    ) -> T:
        """Await *work*, re-mapping its browser failures to transients.

        A Playwright timeout (a slow load, an await_list selector or download
        that never appears) is retryable, and the page is still alive, so the
        handle is kept. A dead connection poisons the handle so the next
        ``acquire`` rebuilds it (escalating to an engine restart if needed);
        the restart itself does NOT happen here. A navigation the network
        failed (see :data:`_NETWORK_ERROR_CODES`) is retryable and keeps the
        handle too. Anything else propagates.

        Args:
            handle: The worker's page handle, poisoned on a dead connection.
            operation: Name of the operation, for the error message.
            work: The awaitable to guard.
            url: The request's URL, for the error.
            timeout_kind: The transient kind a timeout is reported as.

        Returns:
            Whatever ``work`` returned.

        Raises:
            TransientException: If the browser timed out, its connection
                died, or the network failed the request.
        """
        try:
            return await work
        except PlaywrightTimeoutError as exc:
            raise TransientException(
                f"Playwright timeout during {operation}: {exc}",
                url=url,
                kind=timeout_kind,
            ) from exc
        except Exception as exc:
            if self.should_restart(exc):
                await self._poison_handle(handle)
                raise TransientException(
                    f"Browser connection lost during {operation}: {exc}",
                    url=url,
                    kind=TransientKind.BROWSER_CRASH,
                ) from exc
            if isinstance(exc, PlaywrightError) and _is_network_error(exc):
                # The page is fine; the network failed it, as it fails an
                # httpx request, and the retry is the same.
                raise TransientException(
                    f"Network error during {operation}: {exc}",
                    url=url,
                    kind=TransientKind.NETWORK,
                ) from exc
            raise

    async def _poison_handle(self, handle: WorkerPage) -> None:
        """Drop a dead handle from the cache and close it best-effort."""
        for worker_id, cached in list(self._handles.items()):
            if cached is handle:
                self._handles.pop(worker_id, None)
        with contextlib.suppress(Exception):
            await handle.close()

    async def _resolve(
        self,
        handle: WorkerPage,
        queued: QueuedRequest,
        await_conditions: Sequence[AwaitCondition],
    ) -> Response:
        """The raw navigation path.

        On a navigation/await timeout the DOM is *still* snapshotted and the
        incidentals persisted (for debugging), then a :class:`ResolveTimeout`
        carrying that partial response is raised so the worker can store it and
        retry (store-then-re-raise on timeout).

        Args:
            handle: The worker's page handle.
            queued: The leased request.
            await_conditions: Conditions the step's ``await_list`` declares.

        Returns:
            The navigated document's response.

        Raises:
            ResolveTimeout: On a navigation or await timeout, carrying the
                partial response.
            TransientException: If an interstitial could not be cleared, or
                a via request with a body has no stored parent to stage.
            ScraperConfigError: If a ``via``-less request is not a plain
                GET.
        """
        assert self._db is not None  # guarded by resolve()
        request = queued.request
        page = handle.page
        handle.clear_request_state()

        # The request's timeout (else the transport's) governs every
        # navigation in this resolve.
        timeout_ms = self._timeout_ms(request.request.timeout)
        goto_kwargs: dict[str, Any] = {"timeout": timeout_ms}

        # Left on until the page is reset for the next request: the step's
        # autowait keeps using it.
        handle.end_request = await self._apply_request_headers(page, request)

        # Capture a navigation/await timeout but keep going to snapshot the
        # (partial) DOM below, for debugging.
        # A Playwright wait that ran out, or an interstitial handler that
        # gave up — both mean "we never reached the real content", and both
        # take the snapshot-then-re-raise path below.
        timeout_error: PlaywrightTimeoutError | TransientException | None
        timeout_error = None
        # The HTTP status of the navigation we end up snapshotting, when
        # Playwright surfaces it. None falls back to 200 (e.g. same-document
        # navigations expose no response).
        nav_status: int | None = None
        # The main frame's document responses, in order, and how many of
        # them came before this request's own navigation (a staged parent's,
        # a cleared interstitial's). Page script (``location.href``, a meta
        # refresh, even inline before the goto returns) or an interstitial
        # handler can move the page on to another document, and the snapshot
        # is of the last one.
        documents: list[PlaywrightResponse] = []
        prior_documents = 0

        def _on_response(resp: PlaywrightResponse) -> None:
            if (
                resp.request.is_navigation_request()
                and resp.frame == page.main_frame
            ):
                documents.append(resp)

        page.on("response", _on_response)
        try:
            # Parent-tab staging is only for via (click/form) requests reached
            # FROM a parent page; a plain child request that merely records a
            # parent for lineage must navigate to its OWN url (matches the old
            # driver's `parent_request_id and request.via is not None` guard).
            via: ViaLink | ViaFormSubmit | None = getattr(request, "via", None)
            if queued.parent_request_id is not None and via is not None:
                # The cached parent and what it re-fires are the parent's
                # traffic, not this request's incidentals.
                with handle.capture_paused():
                    staged = await self._stage_parent_tab(
                        page, queued.parent_request_id, timeout_ms=timeout_ms
                    )
                prior_documents = len(documents)
                if staged:
                    # Parent page is loaded from cache; click/submit the via to
                    # navigate through to the child, then snapshot the child DOM.
                    nav_status = await execute_via_navigation(
                        page,
                        via,
                        request.request.url,
                        timeout_ms=timeout_ms,
                    )
                else:
                    # Parent has no stored response. A plain GET (a link, or
                    # a GET form whose url carries the query) can navigate
                    # to the child url; anything with a body only the
                    # parent's form can send.
                    if not _is_plain_get(request.request):
                        raise TransientException(
                            f"Resolve: {_PARENT_NOT_STAGED}",
                            url=request.request.url,
                            kind=TransientKind.NAVIGATION,
                        )
                    nav_response = await page.goto(
                        request.request.url,
                        wait_until="domcontentloaded",
                        **goto_kwargs,
                    )
                    nav_status = nav_response.status if nav_response else None
            else:
                # A via with no parent (a root request with a hand-built via)
                # has no page to click or submit from either.
                if not _is_plain_get(request.request):
                    raise ScraperConfigError(
                        _not_navigable(
                            request.request,
                            "request",
                            "has no via"
                            if via is None
                            else "has no parent page to submit its via from",
                        )
                    )
                nav_response = await page.goto(
                    request.request.url,
                    wait_until="domcontentloaded",
                    **goto_kwargs,
                )
                nav_status = nav_response.status if nav_response else None

            if self._interstitial_handlers:
                # Race the handlers' waitlists against the scraper's await
                # conditions; an interstitial win means the handler interacts
                # with the page first, then the scraper's own conditions are
                # processed.
                winner = await self._race_await_lists(
                    page, await_conditions, timeout_ms=timeout_ms
                )
                if winner is not None:
                    # navigate_through replaces the document; the initial
                    # navigation status now describes the (gone) interstitial,
                    # not the real content, so don't claim it.
                    nav_status = None
                    prior_documents = len(documents)
                    await winner.navigate_through(page)
                    for condition in await_conditions:
                        await self._apply_await_condition(
                            page, condition, timeout_ms=timeout_ms
                        )
            else:
                for condition in await_conditions:
                    await self._apply_await_condition(
                        page, condition, timeout_ms=timeout_ms
                    )
        except (PlaywrightTimeoutError, InterstitialUnresolved) as exc:
            timeout_error = exc
        except TransientException as exc:
            # The via helpers hand their Playwright timeouts (element wait,
            # form fill, navigation) back as transients already; those are
            # timeouts all the same. Anything else they raise is not.
            if not isinstance(exc.__cause__, PlaywrightTimeoutError):
                raise
            timeout_error = exc
        finally:
            page.remove_listener("response", _on_response)
        if len(documents) > prior_documents:
            nav_status = documents[-1].status
        if timeout_error is not None:
            # Playwright's timeout only stops the wait — the browser keeps
            # loading. window.stop() is the programmatic stop button (both
            # engines): abort pending fetches and any uncommitted navigation
            # so the page isn't left mid-navigation for the next reuse, and
            # so the content() snapshot below doesn't race the load.
            # Best-effort: the execution context may die if the navigation
            # commits mid-call; reset/acquire self-heal whatever remains.
            with contextlib.suppress(Exception):
                await page.evaluate("window.stop()")

        # Snapshot the DOM (best-effort) — always, even on timeout. A dead page
        # may refuse content(); fall back to a plain transient then.
        try:
            html_content = await page.content()
            page_url = page.url
        except Exception as exc:
            if timeout_error is not None:
                # The page died before it could be snapshotted, so there is
                # no partial DOM to carry and this cannot be a ResolveTimeout.
                # The timeout is still the cause worth naming.
                raise TransientException(
                    f"Resolve did not reach content: {timeout_error}",
                    url=request.request.url,
                    kind=TransientKind.NAVIGATION,
                ) from timeout_error
            raise TransientException(
                f"Failed to snapshot page during resolve: {exc}",
                url=request.request.url,
                kind=TransientKind.SNAPSHOT,
            ) from exc

        response = Response(
            status_code=nav_status if nav_status is not None else 200,
            url=page_url,
            content=html_content.encode("utf-8"),
            text=html_content,
            headers={"content-type": "text/html; charset=utf-8"},
            request=request,
        )

        # Persist incidentals against this request's row id, then leave the
        # same flush on the handle for what the page fetches while the step
        # waits on it.
        flush = self._capture_flush(handle, queued.request_id)
        await flush()
        handle.flush_captures = flush

        if timeout_error is not None:
            # Carry the partial DOM to the worker, which stores it before the
            # retry so the failed attempt is inspectable. The partial snapshot
            # is not classified: whatever its status, a timed-out resolve is
            # transient by definition (ResolveTimeout is a TransientException).
            raise ResolveTimeout(
                url=request.request.url,
                timeout_seconds=timeout_ms / 1000.0,
                message=f"Resolve did not reach content: {timeout_error}",
                debug_response=response,
            ) from timeout_error

        # Same contract as the HTTP transport: the scraper's classifier
        # decides transient/persistent/pass-through. The browser can't hand
        # over raw wire bytes, so the classifier sees the DOM snapshot and
        # the synthesized headers; when nav_status is None the fallback 200
        # is classified successful by default, so only content-based
        # overrides can act there.
        self.classify_and_raise(
            self._scraper,
            request,
            status_code=response.status_code,
            headers=response.headers,
            body=response.content,
            url=page_url,
        )
        return response

    def _capture_flush(
        self, handle: WorkerPage, request_id: int
    ) -> Callable[[], Awaitable[None]]:
        """Build the flush that stores ``handle``'s captures as the request's.

        Each call awaits outstanding response-body captures first, so every
        row has its body before it is stored: without that the capture
        tasks Playwright fires for the response event may not have finished
        their body() read, leaving content_compressed NULL for a row that a
        downstream incidental= request then tries to promote. It then
        replaces the request's incidentals with everything the page has
        captured since the resolve began, in one transaction: a capture
        stored earlier is stored again with whatever it has gained since (a
        response, a body), never twice. The first call always writes, even
        with nothing captured, since the batch replaces an earlier attempt's;
        a later one skips the write when no capture has changed.

        Args:
            handle: The worker's page handle, whose captures are the
                request's.
            request_id: The request's row id.

        Returns:
            The flush.
        """
        db = self._db
        assert db is not None  # guarded by resolve()
        stored: list[tuple[int | None, bytes | None]] | None = None

        async def flush() -> None:
            nonlocal stored
            await handle.drain_captures()
            captures = list(handle.incidental_requests)
            # A capture changes only by being appended, completed (a
            # response or a failure), or given its body.
            state = [(c.completed_at_ns, c.content_md5) for c in captures]
            if state == stored:
                return
            await db.replace_incidental_requests(request_id, captures)
            stored = state

        return flush

    async def _stage_parent_tab(
        self,
        page: Page,
        parent_request_id: int,
        *,
        timeout_ms: float | None = None,
    ) -> bool:
        """Serve the parent's cached response into the tab via route intercept.

        The sub-requests the staged page re-fires are answered from the
        parent's stored incidentals where one matches
        (:meth:`_parent_sub_requests`), so staging fetches live only what
        the parent's own navigation did not store.

        ``timeout_ms`` (the navigating request's timeout) bounds the staging
        goto; ``None`` leaves Playwright's default in place.

        Args:
            page: The tab to stage into.
            parent_request_id: The parent whose stored response is served.
            timeout_ms: Bound on the staging goto; ``None`` leaves
                Playwright's default in place.

        Returns:
            Whether the parent had a stored response to stage.
        """
        assert self._db is not None
        parent = await self._db.get_stored_response(parent_request_id)
        content_compressed = parent.content_compressed if parent else None
        if parent is None or not content_compressed:
            return False
        body = await self._db.decompress_response(
            content_compressed, parent.compression_dict_id
        )

        headers: dict[str, str] = {}
        if parent.response_headers_json:
            headers = json.loads(parent.response_headers_json)

        await serve_cached_parent(
            page,
            url=parent.response_url,
            body=body,
            headers=headers,
            status=parent.response_status_code,
            timeout_ms=timeout_ms,
            sub_requests=await self._parent_sub_requests(parent_request_id),
        )
        return True

    async def _parent_sub_requests(
        self, parent_request_id: int
    ) -> SubRequestLookup:
        """Answer a staged parent's sub-requests from its stored incidentals.

        A request matches the captures with its method and URL that were
        answered with a stored body; among several, the one that sent the
        same request body. When none did, the earliest, but only if they all
        sent the same body: then they were one request whose body varies
        from load to load (a nonce, a timestamp), and this is it again.
        Captures that sent different bodies were different requests, and
        which of them this one is cannot be told. A capture answers once, so
        a request the parent made twice replays its answers in order. No
        match (no capture, only failed or bodyless ones, all already used, or
        no telling which) is ``None``: the network. The rows are read here,
        once per staging; a body only when it is served.

        Args:
            parent_request_id: The parent whose captures answer.

        Returns:
            The lookup :func:`serve_cached_parent` consults.
        """
        db = self._db
        assert db is not None
        # (capture id, status, storage id) by (method, URL), capture order;
        # a match is removed when it answers.
        candidates: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
        for rec in await db.get_incidental_requests(parent_request_id):
            if rec.storage_id is not None and rec.status_code is not None:
                candidates.setdefault((rec.method, rec.url), []).append(
                    (rec.id, rec.status_code, rec.storage_id)
                )
        sent = await db.get_incidental_request_bodies(parent_request_id)

        async def lookup(
            method: str, url: str, body: bytes | None
        ) -> CachedResponse | None:
            matches = candidates.get((method, url))
            if not matches:
                return None
            match = next((m for m in matches if sent.get(m[0]) == body), None)
            if match is None:
                if len({sent.get(m[0]) for m in matches}) > 1:
                    return None
                match = matches[0]
            matches.remove(match)
            _, status, storage_id = match
            storage = (
                await db.get_incidental_request_storages([storage_id])
            ).get(storage_id)
            if storage is None or storage.content_compressed is None:
                return None
            return CachedResponse(
                status=status,
                headers=json.loads(storage.response_headers_json or "{}"),
                body=await db.decompress_response(
                    storage.content_compressed, storage.compression_dict_id
                ),
            )

        return lookup

    async def _race_await_lists(
        self,
        page: Page,
        scraper_await_list: Sequence[AwaitCondition],
        *,
        timeout_ms: float,
    ) -> InterstitialHandler | None:
        """Race scraper waitlist against interstitial handler waitlists.

        ``timeout_ms`` bounds every condition, on either side, that sets no
        timeout of its own (see :meth:`_apply_await_condition`).

        Each group's conditions are awaited sequentially (conjunction). The two
        sides are not symmetric:

        * The scraper group is *terminal*: if it succeeds, the real content is
          ready (no interstitial → ``None``); if it raises (its selector never
          appeared), that is a genuine resolve timeout and propagates at once.
          We do not wait on the handlers past it.
        * A handler group only ends the race by *succeeding* — that means its
          interstitial is present and it wins. A handler that raises (its marker
          never attached → timeout) merely lost; it isn't present, so the race
          continues on whatever is still pending.

        Losing/pending tasks are cancelled on the way out.

        Returns:
            The winning ``InterstitialHandler``, or ``None`` if the scraper's
            own await conditions completed first (or there is no interstitial
            to handle). When ``None`` is returned the scraper's conditions have
            already been applied, so the caller must not re-apply them.
        """

        async def _run_group(conditions: Sequence[AwaitCondition]) -> None:
            for condition in conditions:
                await self._apply_await_condition(
                    page, condition, timeout_ms=timeout_ms
                )

        # A scraper await list only gets to compete if it actually asserts that
        # real content arrived. Two kinds don't, and both resolve on the first
        # event-loop tick against an interstitial:
        #   * the empty list (a CFCAP scraper that just navigates)
        #   * a list whose every condition is vacuously satisfiable — a
        #     ``state="hidden"``/``"detached"`` selector wait passes when the
        #     element is simply absent, a load-state wait passes because a
        #     challenge page reaches load/networkidle like any other document,
        #     and a URL wait passes because the challenge sits at that URL.
        # Letting either race meant the scraper "won" instantly and we
        # snapshotted the challenge as content: six requests in the CA
        # calctapp_1st run died as persistent HTTP 403 with the challenge HTML
        # stored as their body, retry_count 0, handler never consulted.
        # Non-competing lists are applied after the handlers concede instead.
        tasks: dict[asyncio.Task[None], InterstitialHandler | None] = {}
        scraper_task: asyncio.Task[None] | None = None
        scraper_competes = _asserts_real_content(scraper_await_list)
        if scraper_competes:
            scraper_task = asyncio.create_task(
                _run_group(scraper_await_list), name="scraper"
            )
            tasks[scraper_task] = None
        for handler in self._interstitial_handlers:
            task = asyncio.create_task(
                _run_group(handler.waitlist()),
                name=type(handler).__name__,
            )
            tasks[task] = handler

        pending = set(tasks)
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                # ``done`` may hold both sides at once; read it in a fixed
                # order rather than the set's. Scraper success → no
                # interstitial (None): its content is there.
                scraper_done = scraper_task if scraper_task in done else None
                if (
                    scraper_done is not None
                    and scraper_done.exception() is None
                ):
                    return None
                # A handler finished. A success means its interstitial is
                # present and it wins — even over a scraper failure in the
                # same tick, which it explains; a failure means that
                # interstitial isn't here — drop it and keep racing the rest.
                for task in done:
                    if task is not scraper_task and task.exception() is None:
                        return tasks[task]
                if scraper_done is not None:
                    # A real resolve timeout: propagate now rather than
                    # waiting for handlers to also time out.
                    scraper_done.result()
            # Every handler lost, so no interstitial is present. A scraper list
            # that was held out of the race still has to be honoured before the
            # caller snapshots — apply it here so the ``None`` return means
            # "conditions satisfied, snapshot as-is" either way.
            if not scraper_competes and scraper_await_list:
                await _run_group(scraper_await_list)
            return None
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    async def _apply_await_condition(
        page: Page, condition: AwaitCondition, *, timeout_ms: float
    ) -> None:
        """Apply one await_list directive before snapshotting.

        A condition's own ``timeout`` wins; one without waits ``timeout_ms``
        (the request's, else the transport's) rather than Playwright's
        default, like every other wait in a resolve.
        """
        if isinstance(condition, WaitForTimeout):
            await asyncio.sleep(condition.timeout / 1000.0)
            return
        timeout = (
            timeout_ms if condition.timeout is None else condition.timeout
        )
        if isinstance(condition, WaitForSelector):
            await page.wait_for_selector(
                condition.selector,
                state=condition.state,
                timeout=timeout,
            )
        elif isinstance(condition, WaitForLoadState):
            await page.wait_for_load_state(
                condition.state,
                timeout=timeout,
            )
        elif isinstance(condition, WaitForURL):
            await page.wait_for_url(condition.url, timeout=timeout)

    async def resolve_archive(
        self,
        handle: WorkerPage,
        queued: QueuedRequest,
    ) -> ArchiveStream:
        """Trigger a browser download, stage it to a temp file, stream from it.

        Stages the parent tab (if any), triggers the download via the request's
        ``via``, then waits for ``download.path()`` under the request's timeout.
        The worker owns the download decision + save (a skip never reaches
        here). A dead connection
        mid-download follows the same poison + transient re-map as ``resolve``.

        Args:
            handle: The worker's page handle.
            queued: The leased archive request.

        Returns:
            The staged archive stream.

        Raises:
            RuntimeError: If the request has a parent to stage but the
                transport was constructed without a DB.
        """
        if (
            queued.parent_request_id is not None
            and queued.request.via is not None
            and self._db is None
        ):
            raise RuntimeError(
                "PlaywrightTransport.resolve_archive needs a DB reference to "
                "stage a parent tab; construct with db=..."
            )
        return await self._crash_guard(
            handle,
            "resolve_archive",
            self._resolve_archive(handle, queued),
            url=queued.request.request.url,
            timeout_kind=TransientKind.ARCHIVE,
        )

    async def _resolve_archive(
        self, handle: WorkerPage, queued: QueuedRequest
    ) -> FileArchiveStream:
        """The raw archive-download path.

        Records no incidentals: nothing here persists them, and the file's
        own response would be one.

        Args:
            handle: The worker's page handle.
            queued: The leased archive request.

        Returns:
            The staged archive stream.
        """
        with handle.capture_paused():
            remove_headers = await self._apply_request_headers(
                handle.page, queued.request
            )
            try:
                return await self._download_archive(handle.page, queued)
            finally:
                await remove_headers()

    async def _download_archive(
        self, page: Page, queued: QueuedRequest
    ) -> FileArchiveStream:
        """Stage the parent, trigger the download, classify the result.

        Args:
            page: The tab the download is triggered from.
            queued: The leased archive request.

        Returns:
            The staged archive stream.

        Raises:
            TransientException: If the parent has no stored response to
                stage.
        """
        request = queued.request

        timeout_ms = self._timeout_ms(request.request.timeout)
        # As in ``resolve``: only a via is clicked or submitted on the
        # parent's page; a via-less child records its parent for lineage
        # only and downloads from its own URL (an archive step's children
        # have a parent with no stored body to stage).
        if queued.parent_request_id is not None and request.via is not None:
            staged = await self._stage_parent_tab(
                page, queued.parent_request_id, timeout_ms=timeout_ms
            )
            if not staged:
                raise TransientException(
                    f"Archive download: {_PARENT_NOT_STAGED}",
                    url=request.request.url,
                    kind=TransientKind.ARCHIVE,
                )

        result = await self._execute_via_download(request, page)

        if isinstance(result, FileArchiveStream):
            # The browser rendered the archive inline (Firefox pdf.js)
            # instead of downloading it; the stream is already staged over a
            # temp file, so the rest of the pipeline (including
            # finish_archiving's unlink) is identical to a real download.
            stream = result
        else:
            download, observed = result
            # Download.path() has no native timeout: a server that starts
            # the response then trickles/stalls would hang forever. The
            # request's (else the transport's) timeout is the hard deadline.
            download_timeout = timeout_ms / 1000.0
            try:
                download_path = await asyncio.wait_for(
                    download.path(), timeout=download_timeout
                )
            except TimeoutError as exc:
                # The browser keeps downloading after we stop waiting; left
                # running, every retry would stack another copy beside it.
                # Best-effort: the timeout is the error worth reporting.
                with contextlib.suppress(Exception):
                    await download.cancel()
                raise TransientException(
                    f"Archive download exceeded timeout of {download_timeout}s",
                    url=request.request.url,
                    kind=TransientKind.ARCHIVE,
                ) from exc
            if download_path is None:
                raise TransientException(
                    "Archive download produced no file",
                    url=request.request.url,
                    kind=TransientKind.ARCHIVE,
                )
            # The download's own response, when the browser reported one:
            # the row records what the server actually sent, not a
            # placeholder 200. A download with no observed response (a
            # same-document trigger) keeps the placeholder.
            stream = FileArchiveStream(
                status_code=observed.status if observed is not None else 200,
                headers=dict(observed.headers) if observed is not None else {},
                url=download.url or request.request.url,
                file_path=str(download_path),
            )

        # Same contract as the HTTP stream path: the scraper's classifier
        # sees the status + headers before a byte is saved. The staged file
        # is released on a verdict that raises, exactly as finish_archiving
        # would after a save.
        try:
            self.classify_and_raise(
                self._scraper,
                request,
                status_code=stream.status_code,
                headers=stream.headers,
                body=None,
                url=stream.url,
            )
        except BaseException:
            await self.finish_archiving(stream)
            raise
        return stream

    async def _apply_request_headers(
        self, page: Page, request: Request
    ) -> Callable[[], Awaitable[None]]:
        """Put the scraper's defaults, the request's headers, and its cookies on the wire.

        The headers go only to the request's own origin: the document,
        same-origin redirects and the page's same-origin sub-requests, not
        the third-party hosts it loads scripts and frames from, as the HTTP
        transport sends nothing to those. A route on the origin adds them
        and falls through (``fallback``), so the page's other routes still
        see every request; the caller removes it when the request is done,
        so nothing from it reaches the next request on this reused page. A
        redirect to another origin still carries them: Playwright re-sends a
        route's header overrides on every redirect hop. The route exists
        only while there are headers to send: any route turns the browser's
        HTTP cache off for the whole page.

        Per-request cookies join the context's jar for the request's URL, so
        they outlive the request: every worker sends them to that site from
        then on, and ``export_cookies`` saves them for the next run. That
        diverges from the HTTP transport, which scopes them to the one
        request (see ``HTTPRequestParams.cookies``). A browser has no
        per-request ``Cookie`` header, and Playwright ignores an override of
        it.

        Returns:
            Removes the headers' route; call it once the request is done.
        """
        params = request.request
        if params.cookies:
            # The dict literals are valid SetCookieParams; typed loosely
            # because playwright's public API does not export the TypedDict.
            cookies: list[Any] = [
                {"name": name, "value": value, "url": params.url}
                for name, value in params.cookies.items()
            ]
            await page.context.add_cookies(cookies)

        headers = merge_headers(self._default_headers, params.headers)
        if not headers:

            async def _nothing_to_remove() -> None:
                return None

            return _nothing_to_remove

        # One value per name: a header the browser set itself gives way to
        # ours, whatever either spells it.
        names = {name.lower() for name in headers}

        async def _add_headers(route: Route) -> None:
            sent = {
                name: value
                for name, value in route.request.headers.items()
                if name.lower() not in names
            }
            await route.fallback(headers={**sent, **headers})

        pattern = _origin_pattern(params.url)
        await page.route(pattern, _add_headers)

        async def _remove() -> None:
            # Best-effort: a page that died mid-request has no routes left.
            with contextlib.suppress(Exception):
                await page.unroute(pattern, _add_headers)

        return _remove

    async def _execute_via_download(
        self, request: Request, page: Page
    ) -> tuple[Download, PlaywrightResponse | None] | FileArchiveStream:
        """Click the request's ``via`` target and return the resulting archive.

        A request with no ``via`` navigates straight to its URL instead, which
        must then be a plain GET. Normally the click (or navigation) triggers a browser ``download`` event and the
        :class:`Download` is returned with the response the browser reported
        for it (``None`` if it reported none). But Firefox/camoufox opens some files
        (PDFs) in its built-in viewer and *navigates* the page to the file
        instead of downloading it — no ``download`` event ever fires. In that
        case the navigation's response bytes are staged to a temp file and
        returned as a ready :class:`FileArchiveStream` instead. See
        :meth:`_await_download_or_inline`.

        The request's (else the transport's) timeout is the millisecond
        deadline on the element wait, the download wait and the click — the
        click's "wait for scheduled navigations" phase would otherwise use
        Playwright's own default, ignoring a longer user timeout.

        Args:
            request: The archive request carrying the ``via``.
            page: The tab to act on.

        Returns:
            The :class:`Download` and the response observed for it, or a
            ready :class:`FileArchiveStream` for an inline render.

        Raises:
            ValueError: If ``via`` is neither a link nor a form submit.
            ScraperConfigError: If a ``via``-less archive request is not a
                plain GET.
        """
        params = request.request
        timeout_ms = self._timeout_ms(params.timeout)
        click_kwargs: dict[str, Any] = {"timeout": timeout_ms}

        if isinstance(request.via, ViaLink):
            element = await wait_for_required_element(
                page,
                request.via.selector.for_playwright(),
                request.request.url,
                timeout_ms=timeout_ms,
            )
            # Drop target=_blank so the click can't open the file in a new tab
            # (engine-agnostic complement to the Firefox open_newwindow pref) —
            # an orphan tab would leak since we reuse one page per worker.
            await element.evaluate("el => el.removeAttribute('target')")

            async def _click_link() -> None:
                await element.click(**click_kwargs)

            return await self._await_download_or_inline(
                page, request, _click_link, timeout_ms=timeout_ms
            )

        if isinstance(request.via, ViaFormSubmit):
            submit = await prepare_form_submit(
                page, request.via, request.request.url, timeout_ms=timeout_ms
            )
            return await self._await_download_or_inline(
                page, request, submit, timeout_ms=timeout_ms
            )

        if request.via is None:
            if not _is_plain_get(params):
                raise ScraperConfigError(
                    _not_navigable(params, "archive request")
                )

            async def _navigate() -> None:
                try:
                    await page.goto(
                        params.url, wait_until="commit", timeout=timeout_ms
                    )
                except PlaywrightError as exc:
                    # A navigation that turns into a download is aborted by
                    # the browser; the download event carries on without it.
                    if not _is_download_abort(exc):
                        raise

            return await self._await_download_or_inline(
                page, request, _navigate, timeout_ms=timeout_ms
            )

        raise ValueError(
            f"Archive download requires ViaLink, ViaFormSubmit or no via, "
            f"got {type(request.via)}"
        )

    async def _await_download_or_inline(
        self,
        page: Page,
        request: Request,
        trigger: Callable[[], Awaitable[None]],
        *,
        timeout_ms: float,
    ) -> tuple[Download, PlaywrightResponse | None] | FileArchiveStream:
        """Fire ``trigger`` and return the download — or inline-rendered bytes.

        A real download fires a ``download`` event while the page stays put; an
        inline render (Firefox opening a PDF in pdf.js) instead *navigates* the
        main frame to the file and fires no download event. We register both a
        ``download`` waiter and a main-frame ``framenavigated`` waiter (counted
        only once the main frame has requested a new document) before the
        trigger, then race them:

        * download event first  -> return the :class:`Download` plus the
          response observed for its URL (normal path);
        * navigation first       -> the browser rendered the file inline, so we
          stage the captured response's bytes to a temp file and return them
          as a ready :class:`FileArchiveStream`.

        A response listener runs throughout so the inline branch has the file's
        own response body to hand. If neither a download nor a usable inline
        body materializes, or the main frame landed on an HTML page with an
        error status (whatever file it embeds), that page goes to the
        scraper's classifier, so a 404 fails the way it does over HTTP; a
        page the classifier accepts raises a
        :class:`TransientException` so the worker retries (mirroring the old
        ``expect_download`` timeout).

        Args:
            page: The tab the download is triggered from.
            request: The archive request, for classifying a landed page.
            trigger: Fires the click or navigation.
            timeout_ms: Deadline for the download and navigation waits.

        Returns:
            The :class:`Download` and the response observed for it, or a
            ready :class:`FileArchiveStream` for an inline render.

        Raises:
            TransientException: If neither a download nor usable inline
                bytes materialized.
        """
        wait_kwargs: dict[str, Any] = {"timeout": timeout_ms}

        # Every response, by URL, so a download's own status + headers can be
        # looked up (Playwright's Download carries neither); and the
        # file-ish ones in order, so an inline render can be reconstructed
        # from the navigation's own response body (the last one wins — a
        # redirect chain ends on the real file).
        observed: dict[str, PlaywrightResponse] = {}
        captured: list[PlaywrightResponse] = []
        # The main frame's document responses, in order: the last is the
        # page a navigation landed on, after any redirects.
        documents: list[PlaywrightResponse] = []

        def _on_response(resp: PlaywrightResponse) -> None:
            observed[resp.url] = resp
            if _is_inline_file(resp, page.main_frame):
                captured.append(resp)
            if (
                resp.frame == page.main_frame
                and resp.request.is_navigation_request()
            ):
                documents.append(resp)

        # The race itself is one future: the first of `download` /
        # main-frame `framenavigated` resolves it (a Download for the normal
        # path, None for an inline render). Listeners attach synchronously,
        # so they're in place before the trigger can produce either event.
        outcome: asyncio.Future[Download | None] = (
            asyncio.get_running_loop().create_future()
        )

        def _on_download(download: Download) -> None:
            if not outcome.done():
                outcome.set_result(download)

        # Whether the main frame has requested a new document since the
        # trigger. A same-document move (``history.pushState``, a hash
        # change) fires ``framenavigated`` too, but requests nothing, and a
        # page may make one before it starts the real download.
        document_requested = False

        def _on_request(req: PlaywrightRequest) -> None:
            nonlocal document_requested
            if req.frame == page.main_frame and req.is_navigation_request():
                document_requested = True

        def _on_framenavigated(frame: Frame) -> None:
            if (
                frame == page.main_frame
                and document_requested
                and not outcome.done()
            ):
                outcome.set_result(None)

        page.on("request", _on_request)
        page.on("response", _on_response)
        page.on("download", _on_download)
        page.on("framenavigated", _on_framenavigated)
        try:
            try:
                await trigger()
            except PlaywrightTimeoutError:
                # An inline navigation can trip the click's own auto-wait for
                # "scheduled navigations"; the outcome future is the real
                # arbiter of what actually happened, so don't fail here.
                pass

            timeout_s = timeout_ms / 1000.0
            try:
                result = await asyncio.wait_for(outcome, timeout=timeout_s)
            except TimeoutError as exc:
                raise TransientException(
                    "Archive trigger produced neither a download nor an "
                    "inline render before the timeout",
                    url=page.url,
                    kind=TransientKind.ARCHIVE,
                ) from exc

            if result is not None:
                return result, observed.get(result.url)

            # The page navigated instead of downloading — an inline render.
            # Let the file's response settle, then take its bytes. Reading
            # them gets the request's timeout, as ``download.path()`` does:
            # ``Response.body()`` waits for the whole body with no deadline
            # of its own, so a stalled file would hold the worker.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_s
            with contextlib.suppress(PlaywrightTimeoutError):
                await page.wait_for_load_state("load", **wait_kwargs)
            landed = documents[-1] if documents else None
            # A page the main frame landed on with an error status is the
            # answer, even when it embeds a file (a help PDF in an iframe):
            # that file was never the one requested.
            if landed is None or landed in captured or landed.status < 400:
                try:
                    # The main frame's own file before any a sub-frame
                    # loaded; the most recent first within each.
                    inline = await self._stage_inline_stream(
                        sorted(
                            captured, key=lambda r: r.frame == page.main_frame
                        ),
                        timeout_s=max(deadline - loop.time(), 0.0),
                    )
                except TimeoutError as exc:
                    # The browser keeps loading the file after we stop
                    # waiting. Best-effort: the timeout is the error worth
                    # reporting.
                    with contextlib.suppress(Exception):
                        await page.evaluate("window.stop()")
                    raise TransientException(
                        f"Inline archive body exceeded timeout of {timeout_s}s",
                        url=page.url,
                        kind=TransientKind.ARCHIVE,
                    ) from exc
                if inline is not None:
                    return inline

            # No file: the browser is showing a page. Its status is the
            # scraper's to judge before the blanket retry below.
            if landed is not None:
                self.classify_and_raise(
                    self._scraper,
                    request,
                    status_code=landed.status,
                    headers=dict(landed.headers),
                    body=None,
                    url=landed.url,
                )
            raise TransientException(
                "Archive trigger navigated inline but no readable file "
                "response was captured",
                url=page.url,
                kind=TransientKind.ARCHIVE,
            )
        finally:
            for event, listener in (
                ("request", _on_request),
                ("response", _on_response),
                ("download", _on_download),
                ("framenavigated", _on_framenavigated),
            ):
                with contextlib.suppress(Exception):
                    page.remove_listener(event, listener)

    @staticmethod
    async def _stage_inline_stream(
        captured: list[PlaywrightResponse], *, timeout_s: float
    ) -> FileArchiveStream | None:
        """Stage an inline-rendered archive from a captured response.

        Prefers the most recent captured file response; skips any whose body is
        unavailable (e.g. Playwright can't surface it), but not one that is
        merely empty. The bytes go to a temp
        file mirroring the one a real Playwright download stages to, so
        ``finish_archiving`` unlinks it exactly like a download.

        Args:
            captured: The file-ish responses observed, in order.
            timeout_s: Deadline for reading the bodies, all of them together.

        Returns:
            The staged stream, or ``None`` when no captured response's body
            could be read.

        Raises:
            TimeoutError: If the body reads outlast ``timeout_s``.
        """  # noqa: DOC502 -- raised by asyncio.timeout
        async with asyncio.timeout(timeout_s):
            for resp in reversed(captured):
                try:
                    body = await resp.body()
                except PlaywrightError:
                    continue
                # An empty body is still the file: a zero-byte export.
                break
            else:
                return None

        def _write_temp() -> str:
            fd, path = tempfile.mkstemp(prefix="jkent-inline-archive-")
            with os.fdopen(fd, "wb") as handle:
                handle.write(body)
            return path

        return FileArchiveStream(
            status_code=resp.status,
            headers=dict(resp.headers),
            url=resp.url,
            file_path=await asyncio.to_thread(_write_temp),
        )

    def _timeout_ms(self, timeout: TimeoutType) -> float:
        """The deadline, in Playwright milliseconds, for one request's waits.

        A request's own timeout (requests-style seconds; a ``(connect,
        read)`` tuple uses the read element), else this transport's.

        Args:
            timeout: The request's own timeout, if it has one.

        Returns:
            The deadline in milliseconds. Never ``None``: every wait gets
            an explicit deadline rather than falling through to
            Playwright's own default.
        """
        if timeout is None:
            return self._timeout * 1000.0
        if isinstance(timeout, tuple):
            timeout = timeout[1]
        return float(timeout) * 1000.0

    @override
    async def finish_archiving(self, stream: ArchiveStream) -> None:
        """Close ``stream``; delete the temp file a Playwright download staged."""
        await stream.aclose()
        if isinstance(stream, FileArchiveStream):
            with contextlib.suppress(FileNotFoundError, OSError):
                await asyncio.to_thread(os.unlink, stream.file_path)

    def _browser_data_root(self) -> Path | None:
        """This run's browser-data directory: ``<run db>.browser-data``.

        Next to the run database, so a resume reuses the profile and it goes
        away with the database; two runs never share one. ``None`` (the
        engine's scratch directory) when there is no file-backed run db.

        Returns:
            The directory, or ``None`` when there is no file-backed run db.
        """
        if self._db is None:
            return None
        database = self._db.engine.url.database
        if not database or database == ":memory:":
            return None
        return Path(f"{database}.browser-data")

    def _build_camoufox_engine(
        self: PlaywrightTransport, _browser_type: str | None
    ) -> BrowserEngine:
        return CamoufoxEngine(
            scraper=self._scraper,
            browser_profile=self._browser_profile,
            headless=self._headless,
            proxy=self._proxy,
            # Disable mouse humanization — it can stall clicks indefinitely.
            humanize=False,
            user_data_root=self._browser_data_root(),
            headed_for=self._headed_for,
        )

    def _build_playwright_engine(
        self: PlaywrightTransport, browser_type: str | None
    ) -> BrowserEngine:
        return PlaywrightEngine(
            scraper=self._scraper,
            browser_profile=self._browser_profile,
            browser_type=browser_type,
            headless=self._headless,
            viewport=_VIEWPORT,
            proxy=self._proxy,
            user_data_root=self._browser_data_root(),
            headed_for=self._headed_for,
        )

    #: Engine key (from
    #: :data:`~jkent.driver.unified_driver.requirements.BROWSERS`) → builder.
    _ENGINE_BUILDERS: ClassVar[
        dict[str, Callable[[PlaywrightTransport, str | None], BrowserEngine]]
    ] = {
        "camoufox": _build_camoufox_engine,
        "playwright": _build_playwright_engine,
    }

    def _build_engine(self) -> BrowserEngine:
        """Pick the engine per the scraper's requirements.

        :meth:`~jkent.driver.unified_driver.requirements.ResolvedRequirements.engine_for`
        makes the choice — the one selection-precedence site — and
        :attr:`_ENGINE_BUILDERS` maps its answer to a constructor. A browser
        nobody chose (``engine_for``'s fallback) reaches the engine as
        ``None``, so a ``browser_profile.browser_type`` can still supply it.

        Returns:
            The engine to launch the browser with.
        """
        engine, browser_type = self._requirements.engine_for(
            self._browser_type
        )
        chosen = self._browser_type or self._requirements.browser
        return self._ENGINE_BUILDERS[engine](
            self, browser_type if chosen else None
        )

    def _require_context(self) -> BrowserContext:
        """The live browser context.

        Returns:
            The context :meth:`open` built.

        Raises:
            RuntimeError: If the transport has not been opened.
        """
        if self._context is None:
            raise RuntimeError("PlaywrightTransport used before open()")
        return self._context

    # --- Cookie persistence ---------------------------------------------

    @override
    async def export_cookies(self) -> str | None:
        """Dump the live context's cookies as JSON, or None if unavailable.

        Returns None (not raises) when the context is gone or already closed —
        e.g. after a Ctrl-C tore the browser down before this best-effort save.

        Returns:
            The serialized cookies, or ``None`` if the context is gone.
        """
        if self._context is None:
            return None
        try:
            return dump_json(await self._context.cookies())
        except PlaywrightError:
            return None

    @override
    async def import_cookies(self, cookies_json: str) -> None:
        """Apply previously-exported cookies to the live context."""
        cookies = json.loads(cookies_json)
        if cookies:
            await self._require_context().add_cookies(cookies)

    # --- Crash recovery (transport-internal) ------------------------------

    @property
    def generation(self) -> int:
        """Monotonic count of how many times the engine was (re)built."""
        return self._generation

    def should_restart(self, exc: BaseException) -> bool:
        """Whether ``exc`` means the browser connection died.

        The engine's predicate (:meth:`BrowserEngine.should_restart`); the
        base one before ``open`` has picked an engine.

        Args:
            exc: The exception to classify.

        Returns:
            Whether the browser connection is dead.
        """
        return (self._engine or BrowserEngine).should_restart(exc)

    async def restart(self, seen_generation: int) -> None:
        """Rebuild the engine once, single-flight under the generation guard.

        If ``seen_generation`` no longer matches the current generation a
        racing caller already rebuilt — this is a no-op. Otherwise the
        poisoned handles are closed and dropped, the context rebuilt, and the
        generation advanced.
        """
        async with self._restart_lock:
            if seen_generation != self._generation:
                return  # another caller already rebuilt this generation
            # Drop every handle: they all reference the dead browser. Close
            # them too, best-effort — a rebuild that then fails (a persistent
            # context cannot restart) leaves that browser up, pages and all.
            handles = list(self._handles.values())
            self._handles.clear()
            for handle in handles:
                with contextlib.suppress(Exception):
                    await handle.close()
            await self._rebuild_context()
            self._generation += 1

    async def _rebuild_context(self) -> None:
        """The browser-touching rebuild step (overridable for tests).

        Default: drive the engine's restart and reassign ``self._context``
        (the single ref ``acquire`` reads). Engines that can't restart raise
        ``TransientException`` from ``restart_context``.

        Raises:
            TransientException: If no engine is attached, or the engine
                cannot restart.
        """
        if self._engine is None:
            raise TransientException(
                "Browser connection lost; no engine attached",
                kind=TransientKind.BROWSER_CRASH,
            )
        self._context = await self._engine.restart_context()
