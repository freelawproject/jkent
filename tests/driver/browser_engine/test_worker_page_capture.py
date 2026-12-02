"""``WorkerPage``'s incidental capture, driven through its Playwright events.

A fake page records the listeners ``WorkerPage`` registers, and the tests
fire ``request`` / ``response`` / ``requestfailed`` at them the way
Playwright does — so no browser is needed.

- A response is matched to the capture of *its* request, not to the first
  open capture with the same URL: two concurrent calls to one GraphQL
  endpoint must not swap bodies.
- A request that fails records Playwright's failure text, so a promotion
  can tell an aborted fetch from a response.
- A response whose body read is then cut short still records its status
  and headers.
- A body is compressed off the event loop.
- Nothing a request started while capture was paused leads to is
  recorded, however late it answers.
- A response that arrives while captures are being drained has its body
  read before the drain returns.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from jkent.driver.browser_engine import worker_page as worker_page_module
from jkent.driver.browser_engine.worker_page import WorkerPage

if TYPE_CHECKING:
    import pytest


class _Page:
    def __init__(self) -> None:
        self.listeners: dict[str, Callable[[Any], None]] = {}

    def on(self, event: str, listener: Callable[[Any], None]) -> None:
        self.listeners[event] = listener


@dataclass(eq=False)
class _Request:
    url: str
    post_data_buffer: bytes | None = None
    resource_type: str = "xhr"
    method: str = "POST"
    headers: dict[str, str] = field(default_factory=dict)
    failure: str | None = None
    redirected_from: _Request | None = None


@dataclass
class _Response:
    request: _Request
    payload: bytes
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    from_service_worker: bool = False

    delay_s: float = 0.0

    async def body(self) -> bytes:
        await asyncio.sleep(self.delay_s)
        return self.payload


def _worker_page() -> tuple[WorkerPage, _Page]:
    page = _Page()
    return WorkerPage(page, frozenset()), page  # type: ignore[arg-type]


async def test_concurrent_calls_to_one_url_keep_their_own_bodies() -> None:
    worker_page, page = _worker_page()
    first = _Request("https://api.example/graphql", b'{"op":"cases"}')
    second = _Request("https://api.example/graphql", b'{"op":"parties"}')
    page.listeners["request"](first)
    page.listeners["request"](second)

    # The second call answers first.
    page.listeners["response"](_Response(second, b"parties"))
    page.listeners["response"](_Response(first, b"cases"))
    await worker_page.drain_captures()

    by_body = {c.body: c for c in worker_page.incidental_requests}
    assert by_body[b'{"op":"cases"}'].content_size_original == len(b"cases")
    assert by_body[b'{"op":"parties"}'].content_size_original == len(
        b"parties"
    )


async def test_a_failed_request_records_why() -> None:
    worker_page, page = _worker_page()
    aborted = _Request(
        "https://api.example/search", failure="net::ERR_ABORTED"
    )
    page.listeners["request"](aborted)

    page.listeners["requestfailed"](aborted)

    (capture,) = worker_page.incidental_requests
    assert capture.failure_reason == "net::ERR_ABORTED"
    assert capture.status_code is None
    assert capture.completed_at_ns is not None


async def test_a_response_survives_a_failure_before_its_body_is_read() -> None:
    """A ``requestfailed`` right after ``response`` (the body stream cut by a
    navigation or ``window.stop``) keeps the status and headers that
    arrived; only the body is lost."""
    worker_page, page = _worker_page()
    request = _Request(
        "https://api.example/search", failure="net::ERR_ABORTED"
    )
    page.listeners["request"](request)

    page.listeners["response"](
        _Response(request, b"hits", status=203, headers={"x-hit": "1"})
    )
    page.listeners["requestfailed"](request)
    await worker_page.drain_captures()

    (capture,) = worker_page.incidental_requests
    assert capture.status_code == 203
    assert capture.response_headers_json == '{"x-hit":"1"}'
    assert capture.failure_reason is None
    assert capture.completed_at_ns is not None


async def test_a_body_is_compressed_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread = threading.current_thread()
    compressed_on: list[threading.Thread] = []
    real_compress = worker_page_module.compress

    def recording_compress(content: bytes) -> bytes:
        compressed_on.append(threading.current_thread())
        return real_compress(content)

    monkeypatch.setattr(worker_page_module, "compress", recording_compress)
    worker_page, page = _worker_page()
    request = _Request("https://api.example/bundle.js")
    page.listeners["request"](request)

    page.listeners["response"](_Response(request, b"bundle"))
    await worker_page.drain_captures()

    assert compressed_on
    assert loop_thread not in compressed_on
    (capture,) = worker_page.incidental_requests
    assert capture.content_size_original == len(b"bundle")


async def test_a_request_started_while_paused_stays_unrecorded() -> None:
    """Its response, and the hops of a redirect it follows, land after the
    pause (staging returns at ``domcontentloaded``) and are still not the
    next navigation's incidentals."""
    worker_page, page = _worker_page()
    started = _Request("https://parent.example/a", resource_type="fetch")
    with worker_page.capture_paused():
        page.listeners["request"](started)
    hop = _Request(
        "https://parent.example/b",
        resource_type="fetch",
        redirected_from=started,
    )
    later_hop = _Request(
        "https://parent.example/c", resource_type="fetch", redirected_from=hop
    )
    own = _Request("https://child.example/x", resource_type="fetch")

    for request in (hop, later_hop, own):
        page.listeners["request"](request)
    page.listeners["response"](_Response(started, b"a"))
    page.listeners["response"](_Response(later_hop, b"c"))
    page.listeners["response"](_Response(own, b"x"))
    await worker_page.drain_captures()

    assert [c.url for c in worker_page.incidental_requests] == [own.url]


async def test_a_response_arriving_during_the_drain_is_drained_too() -> None:
    worker_page, page = _worker_page()
    early = _Request("https://api.example/a")
    page.listeners["request"](early)
    page.listeners["response"](_Response(early, b"a", delay_s=0.05))
    late = _Request("https://api.example/b")

    async def answer_late() -> None:
        await asyncio.sleep(0.01)
        page.listeners["request"](late)
        page.listeners["response"](_Response(late, b"b", delay_s=0.1))

    answering = asyncio.ensure_future(answer_late())
    await worker_page.drain_captures()
    await answering

    sizes = {
        c.url: c.content_size_original for c in worker_page.incidental_requests
    }
    assert sizes == {early.url: 1, late.url: 1}
