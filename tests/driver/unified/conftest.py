"""Shared helpers for unified-driver tests.

The DB and server *fixtures* live in the root ``conftest``; this module holds
the unified-specific helpers — the trivial HTTP scraper and the
archive/inline-render servers. The browser gate is ``tests/driver/conftest``'s.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from aiohttp import web

from jkent.common.decorators import entry, step
from jkent.data_types import (
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    ParsedData,
    Request,
    Response,
)
from tests.servers import StartedServer, start_app


class HttpPageScraper(BaseScraper[dict[str, Any]]):
    """Plain-HTTP scraper: fetch ``{base}/page/{page_id}``, record the body."""

    base = "http://127.0.0.1"

    @entry(dict)
    def fetch_page(self, page_id: int) -> Generator[Request, None, None]:
        yield Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET, url=f"{self.base}/page/{page_id}"
            ),
            step="parse_page",
        )

    @step
    def parse_page(
        self, response: Response
    ) -> Generator[ParsedData[dict[str, Any]], None, None]:
        yield ParsedData(data={"body": response.text})


async def serve_archive_download(body: bytes) -> StartedServer:
    """Serve a parent page with a download link + an attachment endpoint.

    ``/parent`` links to ``/file.bin``; ``/file.bin`` returns ``body`` with a
    ``Content-Disposition: attachment`` header so a browser click downloads it.
    The caller owns teardown via ``await server.aclose()`` and keeps the
    ``body`` it passed in for any equality check.
    """

    async def parent(_req: web.Request) -> web.Response:
        html = (
            "<html><body>"
            "<a id='dl' href='/file.bin'>download</a>"
            "</body></html>"
        )
        return web.Response(status=200, body=html, content_type="text/html")

    async def file_(_req: web.Request) -> web.Response:
        return web.Response(
            status=200,
            body=body,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Disposition": 'attachment; filename="file.bin"',
            },
        )

    app = web.Application()
    app.router.add_get("/parent", parent)
    app.router.add_get("/file.bin", file_)
    return await start_app(app)


async def serve_pdf(body: bytes) -> StartedServer:
    """Serve ``body`` at ``/doc.pdf`` as a real ``application/pdf``.

    No ``Content-Disposition``: whether the browser downloads it (headless
    Chromium) or opens it in its viewer (Firefox's pdf.js) is the browser's
    call, which is the case an archive request must survive.
    """

    async def doc(_req: web.Request) -> web.Response:
        return web.Response(
            status=200, body=body, content_type="application/pdf"
        )

    app = web.Application()
    app.router.add_get("/doc.pdf", doc)
    return await start_app(app)


async def serve_inline_render(body: bytes) -> StartedServer:
    """Serve a parent page whose link renders inline instead of downloading.

    ``/parent`` links to ``/doc.pdf``; ``/doc.pdf`` returns ``body`` as
    ``text/html`` with no ``Content-Disposition``, so every browser *navigates*
    to it rather than firing a ``download`` event — the same shape as Firefox
    opening a real PDF in pdf.js. The ``.pdf`` path matches the transport's
    file-response capture heuristic, making the inline-archive fallback
    deterministic across engines. Teardown is the caller's, via
    ``await server.aclose()``.
    """

    async def parent(_req: web.Request) -> web.Response:
        html = "<html><body><a id='dl' href='/doc.pdf'>view</a></body></html>"
        return web.Response(status=200, body=html, content_type="text/html")

    async def doc(_req: web.Request) -> web.Response:
        return web.Response(status=200, body=body, content_type="text/html")

    app = web.Application()
    app.router.add_get("/parent", parent)
    app.router.add_get("/doc.pdf", doc)
    return await start_app(app)
