"""``PlaywrightEngine.restart_context`` against a real chromium.

- When Playwright's Node.js driver process dies, the error is one
  :meth:`~jkent.driver.browser_engine.engines.base.BrowserEngine.should_restart`
  calls recoverable, so a restart must bring up a working browser again: the
  driver is relaunched along with the browser, not reused dead.
"""

from __future__ import annotations

from typing import Any

import pytest

from jkent.data_types import BaseScraper
from jkent.driver.browser_engine.engines.playwright import PlaywrightEngine

pytestmark = pytest.mark.usefixtures("require_browser")


class _Scraper(BaseScraper[dict[str, Any]]):
    pass


async def _kill_driver(engine: PlaywrightEngine) -> None:
    """Kill the engine's Playwright driver process, as a driver crash would."""
    playwright: Any = engine._playwright
    proc = playwright._impl_obj._connection._transport._proc
    proc.kill()
    await proc.wait()


async def test_restart_recovers_from_a_dead_driver() -> None:
    engine = PlaywrightEngine(_Scraper())
    async with engine.acquire() as context:
        page = await context.new_page()
        await _kill_driver(engine)
        with pytest.raises(Exception, match="Connection closed") as crash:
            await page.goto("data:text/html,before")
        assert engine.should_restart(crash.value)

        restarted = await engine.restart_context()
        page = await restarted.new_page()
        await page.goto("data:text/html,<p>after</p>")
        assert await page.inner_text("p") == "after"
