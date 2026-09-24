"""The ``ScrapeRun`` lifecycle the end-to-end suites drive a scrape through."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from jkent.driver.unified_driver import ScrapeRun
from jkent.driver.unified_driver.wiring import RunHooks

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from jkent.data_types import BaseScraper
    from jkent.driver.archive_handler import AsyncStreamingArchiveHandler
    from jkent.driver.unified_driver.wiring import RunConfig


@contextlib.asynccontextmanager
async def completed_scrape(
    scraper: BaseScraper[Any],
    db_path: Path,
    *,
    config: RunConfig,
    archive_handler: AsyncStreamingArchiveHandler | None = None,
    run_type: type[ScrapeRun] = ScrapeRun,
) -> AsyncGenerator[tuple[ScrapeRun, list[dict[str, Any]]], None]:
    """Open and drive a run to completion; yield it and what reached ``on_data``.

    The run is still open inside the block, so its live state (status,
    compactors) can be read there; it closes on leaving the block, however
    the block exits.

    Args:
        scraper: The scraper to run.
        db_path: The run database file.
        config: The run's configuration.
        archive_handler: Where archive downloads go; the run's default if
            ``None``.
        run_type: ``ScrapeRun`` or a subclass overriding one of its seams.

    Yields:
        The drained run, and every datum ``on_data`` received.
    """
    results: list[dict[str, Any]] = []

    async def on_data(data: dict[str, Any]) -> None:
        results.append(data)

    run = run_type(
        scraper,
        db_path,
        config=config,
        hooks=RunHooks(on_data=on_data),
        archive_handler=archive_handler,
    )
    await run.open()
    try:
        await run.run()
        yield run, results
    finally:
        await run.aclose()
