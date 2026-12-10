"""Which proxy a real chromium's pages go through, profile and engine both set.

Two local proxies answer every request with their own name, so the page
says which one carried it. The engine's explicit proxy wins over a
non-persistent profile's ``context_options`` proxy, not only at launch.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from jkent.data_types import BaseScraper
from jkent.driver.browser_engine.browser_profile import BrowserProfile
from jkent.driver.browser_engine.engines.playwright import PlaywrightEngine

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

pytestmark = pytest.mark.usefixtures("require_browser")


class _Scraper(BaseScraper[dict[str, Any]]):
    pass


@asynccontextmanager
async def _naming_proxy(name: str) -> AsyncGenerator[str]:
    """A proxy that answers every request with ``name``; yields its URL."""
    body = f"<p>{name}</p>".encode()

    async def serve(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
            b"Connection: close\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        yield f"http://127.0.0.1:{port}"


async def test_explicit_proxy_carries_the_pages() -> None:
    async with (
        _naming_proxy("profile") as profile_proxy,
        _naming_proxy("explicit") as explicit_proxy,
    ):
        profile = BrowserProfile(
            profile_dir=Path("/nonexistent"),
            schema_version=1,
            name="proxied",
            description="",
            browser_type="chromium",
            channel=None,
            persistent_context=False,
            context_options={"proxy": {"server": profile_proxy}},
        )
        engine = PlaywrightEngine(
            _Scraper(), browser_profile=profile, proxy=explicit_proxy
        )
        async with engine.acquire() as context:
            page = await context.new_page()
            await page.goto("http://jkent-proxy-check.test/")
            assert await page.inner_text("p") == "explicit"
