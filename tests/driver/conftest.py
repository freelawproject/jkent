"""The chromium launch gate shared by every driver test that drives a browser.

One session-scoped probe for the whole ``tests/driver`` tree, so a run with
no launchable browser skips those tests (and says why once) instead of
erroring each of them.
"""

from __future__ import annotations

import asyncio
import warnings

import pytest
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright


async def _browser_launch_failure() -> str | None:
    """Why a real chromium can't be brought up here, or None if it can.

    Raw Playwright with the engine's default launch (headless chromium), so
    the gate depends on no jkent code. Only Playwright's own launch error
    (e.g. "Executable doesn't exist") means "no usable engine"; anything
    else propagates.
    """
    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(headless=True)
        except PlaywrightError as exc:
            return f"{type(exc).__name__}: {exc}".splitlines()[0]
        await browser.close()
    return None


@pytest.fixture(scope="session")
def browser_launch_failure() -> str | None:
    """Session-wide: why no browser engine launches in this env, or None.

    When none does, says why once in the warnings summary, so a run where
    every browser-gated test skipped is not mistaken for a green one.
    """
    reason = asyncio.run(_browser_launch_failure())
    if reason is not None:
        warnings.warn(
            f"browser-gated tests skip: {reason}", RuntimeWarning, stacklevel=1
        )
    return reason


@pytest.fixture(scope="session")
def has_browser(browser_launch_failure: str | None) -> bool:
    """Session-wide flag: True iff a browser engine launches in this env."""
    return browser_launch_failure is None


@pytest.fixture
def require_browser(browser_launch_failure: str | None) -> None:
    """Skip the requesting test unless a browser engine launches here."""
    if browser_launch_failure is not None:
        pytest.skip(f"no launchable browser engine: {browser_launch_failure}")
