"""Browser-engine abstract base class plus shared helpers.

A :class:`BrowserEngine` owns the engine-specific bits of launching a
browser and producing a Playwright :class:`BrowserContext`.  The driver
only ever sees the context; engine internals stay encapsulated.
"""

from __future__ import annotations

import abc
import logging
import shutil
import tempfile
from contextlib import (
    AbstractAsyncContextManager,
    asynccontextmanager,
    nullcontext,
)
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import unquote, urlsplit

from jkent.common.exceptions import ScraperConfigError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from playwright.async_api import BrowserContext

    from jkent.data_types import BaseScraper, DriverRequirement
    from jkent.driver.browser_engine.browser_profile import BrowserProfile

logger = logging.getLogger(__name__)

#: Substrings of the error Playwright raises once the browser, or the page's
#: content process, is gone. See :meth:`BrowserEngine.should_restart`.
DEAD_CONNECTION_MESSAGES: Final = (
    "Connection closed",
    "Browser has been closed",
    "Target page, context or browser has been closed",
    "Page crashed",
    "Target crashed",
)


class BrowserEngine(abc.ABC):
    """Engine-specific browser factory + lifecycle manager.

    The lifecycle is a template shared by every engine: :meth:`acquire`
    enters the engine's run-scoped :meth:`_session` (a Playwright driver, a
    virtual display), opens a context, and tears both down on exit;
    :meth:`restart_context` closes the dead browser and opens a fresh one
    inside the same session. Subclasses supply only :meth:`_open_context`
    and :meth:`_close_context` (plus :meth:`_session` and
    :meth:`_check_restartable` where they differ).

    The driver receives a ``BrowserContext`` from :meth:`acquire` and uses
    it for the rest of its life; on a connection-dead event
    (:meth:`should_restart`) it asks the engine to rebuild via
    :meth:`restart_context`.
    """

    def __init__(
        self,
        scraper: BaseScraper[Any],
        browser_profile: BrowserProfile | None = None,
        user_data_root: Path | None = None,
        headed_for: tuple[DriverRequirement, ...] = (),
    ) -> None:
        """Set up an engine; nothing launches until :meth:`acquire`.

        Args:
            scraper: The scraper the browser serves.
            browser_profile: Launch/context options; ``None`` is anonymous.
            user_data_root: This run's browser-data directory, under which a
                persistent context keeps its profile. ``None`` uses a scratch
                directory that is removed when :meth:`acquire` exits.
            headed_for: The scraper's requirements that need a headed
                browser. Non-empty, the built-in default is headed and a
                headless that still resolves is refused
                (:meth:`_refuse_headless`); empty, headless is fine.
        """
        self._scraper = scraper
        self._browser_profile = browser_profile
        self._user_data_root = user_data_root
        self._headed_for = headed_for
        self._scratch_root: Path | None = None
        self._acquired = False

    def _refuse_headless(
        self, headless: bool, *, explicit: bool | None
    ) -> None:
        """Refuse a headless launch for a scraper that needs a window.

        Subclasses call this from their constructor with the layered value,
        so the error comes at engine construction, before anything launches.

        Args:
            headless: The ``headless`` the browser would launch with.
            explicit: The engine's own ``headless`` setting; ``None`` is unset.

        Raises:
            ScraperConfigError: ``headless`` is true and :attr:`_headed_for`
                is not empty.
        """
        if not (headless and self._headed_for):
            return
        profile = self._browser_profile
        if explicit or profile is None:
            source = "headless=True was passed explicitly"
        else:
            # The built-in default is headed here, so the profile set it.
            source = f"browser profile {profile.name!r} sets headless"
        names = ", ".join(req.name for req in self._headed_for)
        raise ScraperConfigError(
            f"Scraper '{type(self._scraper).__name__}' declares {names}, "
            "which needs a headed browser on a display (Xvfb in the "
            f"container), but {source}"
        )

    def _user_data_dir(self, profile_name: str) -> Path:
        """Where a persistent context for ``profile_name`` keeps its data.

        Args:
            profile_name: Name of the browser profile.

        Returns:
            The profile's user-data directory, under this run's root (or a
            scratch root, created on first use).
        """
        root = self._user_data_root
        if root is None:
            if self._scratch_root is None:
                self._scratch_root = Path(
                    tempfile.mkdtemp(prefix="jkent-browser-data-")
                )
            root = self._scratch_root
        return resolve_user_data_dir(root, profile_name)

    @staticmethod
    def should_restart(exc: BaseException) -> bool:
        """Whether ``exc`` means the browser connection died.

        Pure and side-effect-free. Matches on message because Playwright
        rewraps the channel-layer transport error as a bare ``Exception``.

        A crashed *content process* ("Page crashed" / "Target crashed")
        counts too. Such a page is not ``is_closed()``, so a transport would
        otherwise hand it back and only discover the damage when resetting it
        fails — logging a generic reset warning that reads like a navigation
        race rather than a crash.

        Args:
            exc: The exception to classify.

        Returns:
            Whether the browser connection (or content process) is dead.
        """
        msg = str(exc)
        return any(dead in msg for dead in DEAD_CONNECTION_MESSAGES)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[BrowserContext]:
        """Yield a live ``BrowserContext``; tear it down on exit."""
        try:
            async with self._session():
                try:
                    context = await self._open()
                    self._acquired = True
                    yield context
                finally:
                    # Also after a failed open: a launched browser whose
                    # context never came up must not leak.
                    self._acquired = False
                    await self._close_context()
        finally:
            # Outside the session: a session can create the scratch root
            # (building launch options) and then fail before yielding.
            if self._scratch_root is not None:
                shutil.rmtree(self._scratch_root, ignore_errors=True)
                self._scratch_root = None

    async def restart_context(self) -> BrowserContext:
        """Tear down + rebuild the context after a crash.

        Only valid while :meth:`acquire` is active; calling it outside is a
        programming error (``RuntimeError``). Raises ``TransientException``
        when the engine cannot restart.

        Returns:
            The rebuilt context, with init scripts applied.
        """
        self._check_restartable()
        name = type(self).__name__
        logger.warning("%s: browser connection lost — restarting", name)
        await self._close_context()
        context = await self._open()
        logger.info("%s: browser restarted", name)
        return context

    async def _open(self) -> BrowserContext:
        context = await self._open_context()
        await apply_init_scripts(context, self._browser_profile)
        return context

    def _session(self) -> AbstractAsyncContextManager[None]:
        """Run-scoped resources that outlive restarts. Default: none.

        Returns:
            A context manager held open for the whole :meth:`acquire`.
        """
        return nullcontext()

    def _check_restartable(self) -> None:
        """Raise if :meth:`restart_context` can't run.

        Outside :meth:`acquire` that is a caller bug, not a crash: nothing
        died, so it must not be retried as a ``BROWSER_CRASH``.

        Raises:
            RuntimeError: If called outside :meth:`acquire`.
        """
        if not self._acquired:
            raise RuntimeError(
                f"{type(self).__name__}.restart_context called outside "
                "acquire()"
            )

    @abc.abstractmethod
    async def _open_context(self) -> BrowserContext:
        """Launch the browser and return its context (init scripts excluded)."""

    @abc.abstractmethod
    async def _close_context(self) -> None:
        """Close the context and its browser, best-effort.

        See :func:`close_quietly`; the browser may already be dead.
        """


async def close_quietly(
    what: str, close: Callable[[], Awaitable[object]]
) -> None:
    """Await ``close()``, logging rather than raising a failure.

    Teardown of a browser that may already be dead: the error is expected,
    but a swallowed one is also the only trace of a leaked process, so it is
    logged instead of dropped.
    """
    try:
        await close()
    except Exception:
        logger.warning("closing %s failed", what, exc_info=True)


def layer_options(
    *,
    default: Mapping[str, Any],
    profile: Mapping[str, Any],
    explicit: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge launch options by the one precedence rule every engine follows.

    A profile is a set of defaults: what the engine was explicitly given
    wins over it, and it wins over the engine's built-in defaults. A
    ``None`` in ``explicit`` means "not set", so the option falls through.

    Args:
        default: The engine's built-in defaults.
        profile: The profile's options for this launch.
        explicit: The engine's own settings; ``None`` values are unset.

    Returns:
        The merged options.
    """
    return {
        **default,
        **profile,
        **{key: value for key, value in explicit.items() if value is not None},
    }


def parse_proxy_for_playwright(proxy_url: str) -> dict[str, str]:
    """Convert a proxy URL into Playwright's ``proxy=`` dict.

    Playwright expects ``{"server": "<scheme>://<host>:<port>"}`` with
    credentials in separate ``username`` / ``password`` fields — not
    embedded in the URL.  Accepts any scheme Playwright supports
    (``http``, ``https``, ``socks4``, ``socks5``).

    Args:
        proxy_url: The proxy URL to convert.

    Returns:
        Playwright's ``proxy=`` dict, with any credentials split out.

    Raises:
        ValueError: If ``proxy_url`` has no scheme or no host.
    """
    parts = urlsplit(proxy_url)
    if not parts.scheme or not parts.hostname:
        raise ValueError(f"Invalid proxy URL: {proxy_url!r}")

    # ``hostname`` strips an IPv6 literal's brackets, which the URL needs
    # back before a port can follow it.
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    server = f"{parts.scheme}://{host}"
    if parts.port is not None:
        server += f":{parts.port}"

    result: dict[str, str] = {"server": server}
    if parts.username:
        result["username"] = unquote(parts.username)
    if parts.password:
        result["password"] = unquote(parts.password)
    return result


#: The Chromium switch that forces a direct connection
#: (:attr:`~jkent.data_types.ProxySetting.DIRECT`), whatever the system or
#: environment proxy says.
NO_PROXY_CHROMIUM_ARG: Final = "--no-proxy-server"

#: The Firefox pref that does the same: proxy type 0 is "no proxy".
NO_PROXY_FIREFOX_PREFS: Final[Mapping[str, Any]] = MappingProxyType(
    {"network.proxy.type": 0}
)


def resolve_user_data_dir(root: Path, profile_name: str) -> Path:
    """The persistent-context user data dir for ``profile_name`` under ``root``.

    ``root`` is the run's own browser-data directory
    (:meth:`BrowserEngine.__init__`'s ``user_data_root``), so two runs never
    share a profile. Pure: the engine creates the directory at launch.

    Args:
        root: The run's browser-data directory.
        profile_name: Name of the browser profile.

    Returns:
        The directory the profile's persistent context should use.
    """
    return root / profile_name


async def apply_init_scripts(
    context: BrowserContext,
    profile: BrowserProfile | None,
) -> None:
    """Load the profile's init scripts onto a context via ``add_init_script``.

    No-op when ``profile`` is ``None``.  Centralises the read-then-inject
    loop shared by every engine launch + restart path.
    """
    if profile is None:
        return
    for script_path in profile.init_scripts:
        js = script_path.read_text(encoding="utf-8")
        await context.add_init_script(js)
