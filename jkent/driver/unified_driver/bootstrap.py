"""RunBootstrapper — the canonical entry point for unified scrape runs.

Consolidates the wiring the CLI and ``scripts/run_unified.py`` used to do by
hand:

- **Transport selection** from ``scraper.driver_requirements``
  (:func:`build_transport`): no browser requirement → :class:`HttpxTransport`
  carrying the scraper's SSL context plus the caller's proxy and timeout;
  otherwise :class:`PlaywrightTransport`, whose engine
  :class:`~jkent.driver.unified_driver.requirements.ResolvedRequirements`
  decides. Proxy and timeout are *transport* configuration and live here,
  not on the run — ``ScrapeRun`` never sees them. Both transports resolve
  the proxy by one rule (:func:`~jkent.common.scraper.resolve_proxy`): the
  caller's, else the scraper's ``proxy``, else the environment's.
- **Browser-profile auto-resolution** from ``$JKENT_HOME/profiles/{name}``,
  named by that same resolved choice. A missing profile directory is a
  warning, not an error — the unified engines run fine profile-less.
- **Archive handler** defaulting (:class:`LocalAsyncStreamingArchiveHandler`
  over ``storage_dir``).
- **Seeding and resume**: a run database is pinned to its seed set.
  ``config.seed_params`` is only valid on a database with no requests;
  resuming takes no params. A run that failed before seeding may be
  retried with or without them: without, it seeds from the recorded ones.
- **Signal handling**: SIGINT/SIGTERM → ``run.stop()`` while the run is
  open; the handlers found at install are restored on exit. Process-wide state belongs to the process entry
  point, which this is; hosts that own their signals (Prefect workers)
  pass ``setup_signal_handlers=False``.

Use as an async context manager::

    async with RunBootstrapper(scraper, db_path, storage_dir=store) as run:
        await run.run()
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import threading
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, TypeAlias

from jkent.driver.archive_handler import LocalAsyncStreamingArchiveHandler
from jkent.driver.browser_engine.browser_profile import load_browser_profile
from jkent.driver.database_engine.sql_manager import SQLManager
from jkent.driver.unified_driver.requirements import (
    ResolvedRequirements,
    needs_browser,
)
from jkent.driver.unified_driver.run import ScrapeRun
from jkent.driver.unified_driver.transport.httpx_transport import (
    HttpxTransport,
)
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
)
from jkent.driver.unified_driver.wiring import RunConfig, RunHooks

if TYPE_CHECKING:
    from jkent.data_types import BaseScraper, ProxySetting
    from jkent.driver.archive_handler import AsyncStreamingArchiveHandler
    from jkent.driver.browser_engine.browser_profile import BrowserProfile
    from jkent.driver.unified_driver.transport import Transport

logger = logging.getLogger(__name__)


def _jkent_home() -> Path:
    return Path(os.environ.get("JKENT_HOME", "~/.jkent")).expanduser()


def resolve_browser_profile(
    scraper: BaseScraper[Any],
    *,
    jkent_home: Path | None = None,
) -> BrowserProfile | None:
    """Auto-resolve a browser profile from ``$JKENT_HOME/profiles/{name}``.

    The browser — and with it the profile directory name — comes from
    :class:`ResolvedRequirements`, the one selection site. A scraper with no
    browser preference runs profile-less; so, with a warning, does one whose
    profile directory is missing.

    Args:
        scraper: The scraper whose browser preference selects the profile.
        jkent_home: Root to resolve ``profiles/{name}`` under; ``None``
            uses ``$JKENT_HOME``.

    Returns:
        The resolved profile, or ``None`` to run profile-less.

    Raises:
        FileNotFoundError: The profile directory exists but its manifest is
            missing (see :func:`load_browser_profile`).
        ValueError: The manifest exists but is rejected.
    """  # noqa: DOC502 -- raised by load_browser_profile, not inline
    profile_name = ResolvedRequirements.of(scraper).profile_name
    if profile_name is None:
        return None

    profile_dir = (jkent_home or _jkent_home()) / "profiles" / profile_name
    if not profile_dir.exists():
        logger.warning(
            "Scraper prefers the %s browser profile but none exists at %s; "
            "running without a profile",
            profile_name,
            profile_dir,
        )
        return None
    # A profile that exists but is rejected propagates: launching without it
    # would drop the fingerprint the scraper asked for.
    return load_browser_profile(profile_dir)


def build_transport(
    scraper: BaseScraper[Any],
    *,
    headless: bool | None = None,
    proxy: str | ProxySetting | None = None,
    timeout: float | None = None,
    browser_profile: BrowserProfile | None = None,
    db: SQLManager | None = None,
) -> Transport[Any]:
    """Select + build the transport for ``scraper``'s requirements.

    Pure-HTTP scrapers get an :class:`HttpxTransport` carrying the scraper's
    SSL context, ``proxy``, and ``timeout``; browser scrapers get a
    :class:`PlaywrightTransport` with the same ``proxy`` and ``timeout``.
    On either, ``timeout`` is what a request waits when neither its own
    ``HTTPRequestParams.timeout`` nor its step's ``@step(timeout=)`` is set
    (``DEFAULT_TIMEOUT_S`` when this is unset too).

    Args:
        scraper: The scraper whose requirements select the transport.
        headless: Whether a browser transport launches headless;
            ``None`` leaves it to the browser profile, then the default:
            headless, except for a scraper whose requirements need a headed
            browser (``CFCAP_HANDLER``), which defaults headed and for which
            a headless from here or the profile raises.
        proxy: Proxy URL or :class:`ProxySetting`, over the scraper's
            ``proxy``; ``None`` defers to it, then to the environment.
        timeout: The per-request default, in seconds.
        browser_profile: Profile for a browser transport, if any.
        db: The run database a browser transport shares with the run.

    Returns:
        The transport to run ``scraper`` on.

    Raises:
        ScraperConfigError: ``scraper`` needs a headed browser (see
            :attr:`~jkent.driver.unified_driver.requirements.RequirementSpec.needs_headed`)
            and ``headless`` or ``browser_profile`` makes it headless.
    """  # noqa: DOC502 -- raised by the engine PlaywrightTransport builds
    resolved = ResolvedRequirements.of(scraper)
    if not resolved.needs_browser:
        return HttpxTransport(scraper=scraper, proxy=proxy, timeout=timeout)
    return PlaywrightTransport(
        scraper,
        headless=headless,
        proxy=proxy,
        timeout=timeout,
        browser_profile=browser_profile,
        db=db,
        headed_for=resolved.headed,
    )


#: What ``signal.signal`` reports as the handler it replaced: a Python
#: callable, one of the ``SIG_*`` constants, or ``None`` (not installed
#: from Python).
SignalHandler: TypeAlias = (
    Callable[[int, FrameType | None], object] | int | None
)
SignalHandlers: TypeAlias = dict[signal.Signals, SignalHandler]


def install_signal_handlers(run: ScrapeRun) -> SignalHandlers | None:
    """Route SIGINT/SIGTERM to ``run.stop()`` via :func:`signal.signal`.

    A no-op off the main thread (Python only allows handlers there) and
    where the platform refuses — both log a warning, since a signal will
    then not stop the run gracefully.

    Args:
        run: The run a signal should stop.

    Returns:
        The handlers they replaced, for :func:`restore_signal_handlers`, or
        ``None`` so the caller knows not to restore.
    """
    if threading.current_thread() is not threading.main_thread():
        logger.warning(
            "Not on the main thread: SIGINT/SIGTERM handlers not installed, "
            "so a signal will not stop the run gracefully"
        )
        return None

    def handle_signal(signum: int, _frame: FrameType | None) -> None:
        logger.info(
            "Received %s, initiating graceful shutdown...",
            signal.Signals(signum).name,
        )
        run.stop()
        # Setting the event only schedules its waiters; a loop asleep in
        # its selector would not see them until its next timer. Wake it,
        # as asyncio.Runner's own SIGINT handler does.
        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop().call_soon_threadsafe(lambda: None)

    previous: SignalHandlers = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, handle_signal)
    except (ValueError, AttributeError, OSError) as exc:
        restore_signal_handlers(previous)
        logger.warning(
            "SIGINT/SIGTERM handlers not installed (%s), so a signal will "
            "not stop the run gracefully",
            exc,
        )
        return None
    return previous


def restore_signal_handlers(previous: SignalHandlers) -> None:
    """Reinstall the handlers :func:`install_signal_handlers` replaced.

    A handler that was not installed from Python (``signal.signal``
    reported ``None``) cannot be reinstalled; that signal gets
    ``SIG_DFL``.
    """
    with contextlib.suppress(ValueError, AttributeError, OSError):
        for signum, handler in previous.items():
            signal.signal(
                signum, signal.SIG_DFL if handler is None else handler
            )


class RunBootstrapper:
    """Build, open, and (on exit) tear down a fully-wired :class:`ScrapeRun`.

    ``__aenter__`` returns the opened :class:`ScrapeRun`, ready for
    :meth:`ScrapeRun.run`.

    Args:
        scraper: The scraper instance to run.
        db_path: The run database (created if missing).
        config: The run's knobs (worker count, ``seed_params``,
            breaker policy, error budget …); see :class:`RunConfig`.
            ``config.seed_params`` is only valid on a fresh database —
            resuming with different params silently doing nothing is the
            CLI footgun this guard removes.
        hooks: The host's callbacks; see :class:`RunHooks`.
        storage_dir: Archive download directory; when set (and no explicit
            ``archive_handler`` is given) a
            :class:`LocalAsyncStreamingArchiveHandler` is built over it.
        headless / proxy / timeout / browser_profile / jkent_home: Transport
            configuration, consumed by :func:`build_transport`;
            ``browser_profile`` overrides auto-resolution from
            ``{jkent_home}/profiles``.
        transport: Explicit transport override; skips selection entirely
            (the caller then owns its DB wiring, its proxy/timeout, and
            whether it runs headed: a scraper needing a headed browser is
            not checked against it).
        archive_handler: Explicit archive handler override.
        setup_signal_handlers: Route SIGINT/SIGTERM to ``run.stop()`` while
            the run is open.
    """

    def __init__(
        self,
        scraper: BaseScraper[Any],
        db_path: Path,
        *,
        config: RunConfig | None = None,
        hooks: RunHooks | None = None,
        storage_dir: Path | None = None,
        headless: bool | None = None,
        proxy: str | ProxySetting | None = None,
        timeout: float | None = None,
        browser_profile: BrowserProfile | None = None,
        jkent_home: Path | None = None,
        transport: Transport[Any] | None = None,
        archive_handler: AsyncStreamingArchiveHandler | None = None,
        setup_signal_handlers: bool = True,
    ) -> None:
        """Build the bootstrapper; see the class docstring for arguments."""
        self.config = config or RunConfig()
        self.hooks = hooks or RunHooks()

        self.scraper = scraper
        self.db_path = db_path
        self.storage_dir = storage_dir
        self.headless = headless
        self.proxy = proxy
        self.timeout = timeout
        self.browser_profile = browser_profile
        self.jkent_home = jkent_home
        self.archive_handler = archive_handler
        self.setup_signal_handlers = setup_signal_handlers
        self._explicit_transport = transport
        self._run: ScrapeRun | None = None
        self._previous_signal_handlers: SignalHandlers | None = None

    async def __aenter__(self) -> ScrapeRun:
        """Bootstrap the run on entry.

        Returns:
            The opened run.
        """
        return await self.bootstrap()

    async def __aexit__(self, *exc_info: object) -> None:
        """Close the run and release everything this bootstrapper owns.

        Args:
            *exc_info: The exception that ended the block, if any.
        """
        await self.aclose()

    async def bootstrap(self) -> ScrapeRun:
        """Build the transport + ScrapeRun and open it.

        Returns:
            The opened run.

        Raises:
            RuntimeError: If this bootstrapper is already open.
        """
        if self._run is not None:
            raise RuntimeError("RunBootstrapper is already open")

        if self.config.seed_params is not None:
            await self._reject_seed_params_on_existing_db()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        transport = self._explicit_transport
        if transport is None:
            transport = await self._select_transport()

        archive_handler = self.archive_handler
        storage_dir = self.storage_dir
        if archive_handler is None and storage_dir is not None:
            storage_dir.mkdir(parents=True, exist_ok=True)
            archive_handler = LocalAsyncStreamingArchiveHandler(storage_dir)

        # The run opens the one manager on the database and hands it to the
        # transport (bind_run_db) before the transport opens.
        run = ScrapeRun(
            self.scraper,
            self.db_path,
            config=self.config,
            hooks=self.hooks,
            transport=transport,
            archive_handler=archive_handler,
        )
        await run.open()
        if self.setup_signal_handlers:
            self._previous_signal_handlers = install_signal_handlers(run)
        self._run = run
        return run

    async def _select_transport(self) -> Transport[Any]:
        """Pick and build the transport, resolving a browser's profile.

        Returns:
            The transport the run will use.
        """
        profile: BrowserProfile | None = None
        if needs_browser(self.scraper):
            profile = self.browser_profile or resolve_browser_profile(
                self.scraper, jkent_home=self.jkent_home
            )
        return build_transport(
            self.scraper,
            headless=self.headless,
            proxy=self.proxy,
            timeout=self.timeout,
            browser_profile=profile,
        )

    async def aclose(self) -> None:
        """Restore signals and close the run."""
        previous = self._previous_signal_handlers
        if previous is not None:
            self._previous_signal_handlers = None
            restore_signal_handlers(previous)
        if self._run is not None:
            try:
                await self._run.aclose()
            finally:
                self._run = None

    async def _reject_seed_params_on_existing_db(self) -> None:
        """seed_params on an already-seeded DB is an error, not a no-op.

        ``ScrapeRun`` ignores ``seed_params`` once the queue already has
        requests, which silently discards the caller's intent. Mirror that
        gate exactly — on request rows, not on run metadata, which ``open()``
        writes before any seeding so a fresh-but-failed run can still be
        retried with the same params. The check only reads: a writable open
        would migrate the run schema into whatever file ``db_path`` names.

        Raises:
            ValueError: If the database already holds a seeded run.
            NotARunDatabaseError: If ``db_path`` is a SQLite file that is not
                a run database.
        """  # noqa: DOC502 -- NotARunDatabaseError is raised by SQLManager.open
        # A 0-byte file holds no run either (``SQLManager.open`` refuses it).
        if not self.db_path.exists() or self.db_path.stat().st_size == 0:
            return
        async with SQLManager.open(self.db_path, read_only=True) as sql:
            if not await sql.has_any_requests():
                return
            existing = await sql.get_run_metadata()
        scraper_name = existing.scraper_name if existing else None
        raise ValueError(
            f"Database {self.db_path} already has a run for scraper "
            f"'{scraper_name}'. seed_params is only valid on a fresh "
            "database; a run is pinned to its seed set, so recreate the run "
            "database to run different params."
        )
