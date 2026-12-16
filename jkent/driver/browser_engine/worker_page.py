"""WorkerPage - a Playwright page bound to a single worker.

Used by the unified driver's Playwright transport. Alongside it,
:func:`serve_cached_parent`, which is the other half of this module's
subject: driving a page's ``route`` layer. :class:`WorkerPage` intercepts
to *record* (and to block) what the page fetches; ``serve_cached_parent``
intercepts to *answer* one navigation from bytes already in hand, and,
given a lookup, the sub-requests that navigation re-fires.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jkent.common.serialization import dump_json
from jkent.driver.database_engine.compression import compress
from jkent.driver.database_engine.sql_manager import IncidentalCapture
from jkent.driver.handles import WorkerHandle

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from playwright.async_api import Page, Request, Response, Route

logger = logging.getLogger(__name__)

# Upper bound on how long ``drain_captures`` waits for in-flight response-body
# reads to finish before it gives up on the stragglers. Capture is normally
# sub-millisecond once the response has arrived; this only guards against a
# body() read that never resolves.
_DRAIN_TIMEOUT_S = 10.0

# URL pre-filter for request-time blocking. Interception is scoped by this
# pattern rather than "**/*" so that only requests that could be blocked pay
# the round trip to the handler. It does not keep the browser's HTTP cache:
# having any route on a page turns the cache off for every request the page
# makes, in Chromium and Firefox alike, however narrow the pattern. A
# *callable* url matcher would collapse to "**/*" (see
# RouteHandler.prepare_interception_patterns), so this must stay a regex.
# resource_type still makes the actual decision in the handler; this only
# narrows what we are willing to look at, so a blockable type served from an
# extensionless URL is fetched normally rather than dropped.
_BLOCKABLE_URL_RE = re.compile(
    r"\.(?:png|jpe?g|gif|webp|avif|bmp|ico|svg"
    r"|woff2?|ttf|otf|eot"
    r"|mp4|webm|ogg|mp3|wav|m4a)(?:[?#]|$)",
    re.IGNORECASE,
)


# Stored response headers a replay from storage must not send. The first
# three describe the body as it crossed the wire, but a stored body is
# served decoded. ``set-cookie`` set the session the response was fetched
# under; replayed, it would roll the context's live cookie jar back to that
# session (browser HTTP caches do not re-apply it either).
_UNREPLAYABLE_HEADERS = frozenset(
    {"content-encoding", "content-length", "transfer-encoding", "set-cookie"}
)


def replayable_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """The stored response headers to fulfill a decoded body with.

    Args:
        headers: The response's stored headers.

    Returns:
        Those headers, less the ones in ``_UNREPLAYABLE_HEADERS``.
    """
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in _UNREPLAYABLE_HEADERS
    }


@dataclass(frozen=True)
class CachedResponse:
    """A stored response to fulfill a request with, its body decoded."""

    status: int
    headers: Mapping[str, str]
    body: bytes


#: Answers a staged page's sub-request from storage: called with the
#: request's method, URL and body; ``None`` sends it to the network.
SubRequestLookup = Callable[
    [str, str, bytes | None], Awaitable[CachedResponse | None]
]


async def serve_cached_parent(
    page: Page,
    *,
    url: str,
    body: bytes,
    headers: Mapping[str, str],
    status: int,
    timeout_ms: float | None = None,
    sub_requests: SubRequestLookup | None = None,
) -> None:
    """Serve a cached response into the tab via route intercept.

    Navigates ``page`` to ``url`` while a one-shot route fulfills it with the
    given body/headers/status, so the tab sits on the real origin showing the
    cached document (ready for a via click/submit). Only
    :func:`replayable_headers` of ``headers`` are sent, and a
    ``content-type`` is defaulted to HTML when absent. ``timeout_ms`` bounds
    the staging goto; ``None`` leaves Playwright's default in place.

    With ``sub_requests``, every other request the page makes until the goto
    returns is offered to it first: a :class:`CachedResponse` answers it
    (headers filtered the same way), ``None`` falls back to the page's other
    routes (the resource blocker) and the network. Requests the page makes
    after ``domcontentloaded`` go to the network. Like any route, the
    catch-all leaves the browser's HTTP cache off for the page while it is
    installed (see ``_BLOCKABLE_URL_RE``); that costs nothing on a page whose
    resource blocker already has a route.

    Takes the parent response as already-decompressed values: the caller owns
    the read, so this stays page-level (the transport reads the run database,
    a host reads whatever view it keeps).
    """
    fulfill_headers = replayable_headers(headers)
    if "content-type" not in {k.lower() for k in fulfill_headers}:
        fulfill_headers["content-type"] = "text/html; charset=utf-8"

    async def _intercept_handler(route: Route) -> None:
        await route.fulfill(status=status, headers=fulfill_headers, body=body)

    async def _sub_request_handler(route: Route) -> None:
        assert sub_requests is not None
        request = route.request
        try:
            cached = await sub_requests(
                request.method, request.url, request.post_data_buffer
            )
        except Exception as exc:
            # A broken stored row must not hang the page's request.
            logger.warning(f"Cached sub-request {request.url} unread: {exc}")
            cached = None
        if cached is None:
            await route.fallback()
            return
        await route.fulfill(
            status=cached.status,
            headers=replayable_headers(cached.headers),
            body=cached.body,
        )

    # Routes are tried newest first, so the document's own route, added
    # last, answers the navigation itself.
    if sub_requests is not None:
        await page.route("**/*", _sub_request_handler)
    await page.route(url, _intercept_handler, times=1)
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    finally:
        await page.unroute(url, _intercept_handler)
        if sub_requests is not None:
            await page.unroute("**/*", _sub_request_handler)


class WorkerPage(WorkerHandle):
    """A Playwright page bound to a single worker, reused across requests.

    Encapsulates per-request state (incidental network requests) so that
    concurrent workers don't corrupt each other's data.

    Response bodies are read asynchronously off the Playwright ``response``
    event. Playwright fires listeners as detached tasks and never awaits them,
    so a naive listener leaves a window where an incidental row is present but
    its ``content_compressed`` is still ``None`` at persist time. Each capture
    is tracked as a task in :attr:`_pending_captures`; :meth:`drain_captures`
    awaits them so a caller that promotes an incidental's body (see the
    transport's ``incidental=`` request handling) is guaranteed the body is
    actually there.
    """

    def __init__(
        self,
        page: Page,
        excluded_resource_types: frozenset[str],
        blocked_resource_types: set[str] | None = None,
    ):
        """Wrap one Playwright page and start recording its network.

        Args:
            page: The Playwright page this handle owns.
            excluded_resource_types: Resource types fetched but whose
                bodies are not stored.
            blocked_resource_types: Resource types aborted before they
                reach the network; empty or ``None`` disables blocking.
        """
        self.page = page
        self.incidental_requests: list[IncidentalCapture] = []
        # Each capture by the Playwright ``Request`` it records. A response
        # or failure event carries that object, so it finds its own capture
        # — matching on URL would hand one of two concurrent calls to the
        # same endpoint (GraphQL, paginated XHR) the other's body.
        self._captures: dict[Request, IncidentalCapture] = {}
        self._excluded_resource_types = excluded_resource_types
        # ``excluded`` is a *response*-time knob (fetch it, don't store the
        # body); ``blocked`` is a *request*-time one (never fetch it at all).
        # Empty disables blocking entirely — that is the single switch for
        # getting these resources back if a scraper turns out to need them.
        self._blocked_resource_types = blocked_resource_types or set()
        self._pending_captures: set[asyncio.Task[None]] = set()
        # How many requests this page has been reused for. The transport
        # recycles on this rather than on wall-clock: what accumulates on a
        # long-lived page is per-navigation network state, which scales with
        # requests served, not with time.
        self.uses = 0
        # Off for the length of :meth:`capture_paused`.
        self._capturing = True
        # The requests the last pause saw start, and the redirect hops they
        # led to. Each stays unrecorded after the pause ends: the parent's
        # sub-requests outlive staging, which returns at domcontentloaded.
        self._uncaptured: set[Request] = set()
        #: Undoes what the transport put on the page for its current request
        #: (the request's header route). Awaited when the page is reset for
        #: the next one, not when the resolve returns: the step's autowait
        #: keeps using the page, and its late fetches are the request's too.
        self.end_request: Callable[[], Awaitable[None]] | None = None
        self._register_network_listeners()

    def _will_block(self, resource_type: str, url: str) -> bool:
        """Whether this request is dropped before it reaches the network.

        The single predicate behind both the route handler and incidental
        recording, so a request is never aborted-but-recorded (a phantom row
        that never completes) nor fetched-but-unrecorded.

        Args:
            resource_type: Playwright's resource type for the request.
            url: The request URL.

        Returns:
            Whether the request is aborted rather than sent.
        """
        return (
            resource_type in self._blocked_resource_types
            and _BLOCKABLE_URL_RE.search(url) is not None
        )

    def _register_network_listeners(self) -> None:
        """Register network request/response listeners for incidental tracking.

        Listeners are synchronous: ``on_request`` builds the incidental row
        inline, ``on_failed`` records why a request got no response, and
        ``on_response`` records the status and headers inline and spawns a
        tracked task for the async body read so
        :meth:`drain_captures` can await it deterministically.
        """
        incidentals = self.incidental_requests
        captures = self._captures
        uncaptured = self._uncaptured

        def on_request(request: Request) -> None:
            if not self._capturing or request.redirected_from in uncaptured:
                uncaptured.add(request)
                return
            # Blocked requests are aborted by the route handler, so recording
            # one would leave an incidental row that never completes and reads
            # as a hung sub-request in diagnostics.
            if self._will_block(request.resource_type, request.url):
                return
            # post_data_buffer is the raw request body (form/JSON/GraphQL);
            # None for GETs. Captured so incidental matching can disambiguate
            # multiple requests to the same URL by body (e.g. GraphQL ops).
            try:
                post_body = request.post_data_buffer
            except Exception:
                post_body = None
            capture = IncidentalCapture(
                resource_type=request.resource_type,
                method=request.method,
                url=request.url,
                headers_json=dump_json(request.headers),
                body=post_body,
                started_at_ns=time.time_ns(),
            )
            incidentals.append(capture)
            captures[request] = capture

        def on_failed(request: Request) -> None:
            capture = captures.get(request)
            if capture is None or capture.completed_at_ns is not None:
                return
            capture.failure_reason = request.failure or "request failed"
            capture.completed_at_ns = time.time_ns()

        def on_response(response: Response) -> None:
            if not self._capturing:
                return
            capture = captures.get(response.request)
            if capture is None or capture.completed_at_ns is not None:
                return
            # Status and headers are recorded here, not in the body task: a
            # ``requestfailed`` that fires before that task runs (the body
            # stream cut by a navigation or window.stop) would otherwise
            # find the capture unanswered and claim it.
            capture.status_code = response.status
            capture.response_headers_json = dump_json(response.headers)
            capture.completed_at_ns = time.time_ns()
            # Playwright exposes no HTTP-cache flag; service-worker delivery
            # is the only "served without hitting origin" signal available,
            # so that's what from_cache records. A true disk/memory cache
            # hit is NOT distinguished here.
            capture.from_cache = response.from_service_worker
            if capture.resource_type in self._excluded_resource_types:
                return
            task = asyncio.ensure_future(self._capture_body(capture, response))
            self._pending_captures.add(task)
            task.add_done_callback(self._pending_captures.discard)

        self.page.on("request", on_request)
        self.page.on("requestfailed", on_failed)
        self.page.on("response", on_response)

    async def install_request_blocking(self) -> None:
        """Abort blocked resource types before they reach the network.

        Installed once per page and left in place across ``reset_for_reuse``.
        Anything matching the URL pre-filter but not a blocked type falls
        through to the normal path, so the pattern can stay coarse.
        """
        if not self._blocked_resource_types:
            return

        async def _handle(route: Route) -> None:
            request = route.request
            if self._will_block(request.resource_type, request.url):
                await route.abort()
            else:
                # fallback(), not continue_(): leaves the request to any
                # other matching route (the cached-parent intercept) and
                # then the default path.
                await route.fallback()

        await self.page.route(_BLOCKABLE_URL_RE, _handle)

    @staticmethod
    async def _capture_body(
        incidental: IncidentalCapture, response: Response
    ) -> None:
        """Read ``response``'s body into ``incidental``, its capture."""
        try:
            content = await response.body()
            # Off the loop: a page's JS bundles and PDFs run to megabytes,
            # and every other worker's I/O and pacing waits on the loop.
            incidental.set_body(
                content, await asyncio.to_thread(compress, content)
            )
        except Exception as e:
            logger.debug(
                f"Failed to capture content for {response.request.url}: {e}"
            )

    async def drain_captures(self, timeout: float = _DRAIN_TIMEOUT_S) -> None:
        """Await outstanding response-body captures before a snapshot/persist.

        Makes incidental capture deterministic: after this returns, every
        response event seen so far has finished writing its body into the
        incidental row (or been abandoned on timeout). The page stays live
        while this waits, so a response that arrives mid-drain is waited on
        too, under the same overall ``timeout``. Stragglers still pending
        after it are cancelled rather than blocking forever.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while pending := [t for t in self._pending_captures if not t.done()]:
            _, still_pending = await asyncio.wait(
                pending, timeout=max(0.0, deadline - loop.time())
            )
            if not still_pending:
                continue
            for task in still_pending:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            return

    def clear_request_state(self) -> None:
        """Reset per-request state between navigations."""
        # The flush stores this list against the request that armed it, so
        # it must not outlive that request's captures.
        self.flush_captures = None
        self.incidental_requests.clear()
        self._captures.clear()
        # Cancel any capture tasks that outlived their request so their late
        # writes can't land on the next request's (cleared) incidental list.
        for task in self._pending_captures:
            task.cancel()
        self._pending_captures.clear()

    @contextlib.contextmanager
    def capture_paused(self) -> Iterator[None]:
        """Record no incidentals for the duration, and none left after.

        For a navigation whose sub-requests nobody persists — the archive
        path, where the file's own response would otherwise be captured as
        one and its whole body read and compressed a second time; parent
        staging, whose traffic is not the child's. A request that starts
        during the pause stays unrecorded when it answers (or redirects)
        after it, until the next pause.
        """
        self.clear_request_state()
        self._uncaptured.clear()
        self._capturing = False
        try:
            yield
        finally:
            self._capturing = True
            self.clear_request_state()

    async def reset_for_reuse(self) -> None:
        """Lightweight cleanup between requests."""
        self.uses += 1
        end_request, self.end_request = self.end_request, None
        if end_request is not None:
            await end_request()
        # Clear before navigation to discard stale events from the prior
        # page's in-flight sub-resources that may land during the goto.
        self.clear_request_state()
        # The prior request may have left a navigation in flight (a timed-out
        # or abandoned goto keeps loading in the browser after Playwright
        # stops waiting); it would race the about:blank goto below
        # ("interrupted by another navigation" / NS_BINDING_ABORTED).
        # window.stop() aborts pending fetches and uncommitted navigations —
        # best-effort, since the execution context dies if that navigation
        # commits mid-call.
        with contextlib.suppress(Exception):
            await self.page.evaluate("window.stop()")
        await self.page.goto("about:blank", wait_until="commit")
        # Clear again to remove any events fired by the about:blank
        # navigation itself.
        self.clear_request_state()

    async def close(self) -> None:
        """Close the underlying Playwright page."""
        await self.page.close()
