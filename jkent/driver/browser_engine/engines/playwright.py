"""Playwright engine: wraps the standard ``async_playwright()`` lifecycle.

Supports both the persistent-context launch path (used by FF_ALIKE /
CHROME_ALIKE profiles with cached user data) and the standard
``launch() + new_context()`` path (used by tests + scrapers without
a profile).  The standard path supports ``restart_context()``; the
persistent path does not (matches today's behaviour).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from playwright.async_api import async_playwright
from typing_extensions import override

from jkent.common.exceptions import TransientException, TransientKind
from jkent.common.scraper import ProxySetting
from jkent.driver.browser_engine.engines.base import (
    NO_PROXY_CHROMIUM_ARG,
    NO_PROXY_FIREFOX_PREFS,
    BrowserEngine,
    close_quietly,
    layer_options,
    parse_proxy_for_playwright,
)

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.async_api import (
        Browser,
        BrowserContext,
        BrowserType,
        Playwright,
    )

    from jkent.data_types import BaseScraper, DriverRequirement
    from jkent.driver.browser_engine.browser_profile import BrowserProfile

#: The browser launched when neither the engine nor its profile names one.
_DEFAULT_BROWSER_TYPE: Final = "chromium"

#: Built-in ``launch()`` options, under the profile's and the engine's own.
_LAUNCH_DEFAULTS: Final[Mapping[str, Any]] = MappingProxyType(
    {"headless": True}
)

#: Built-in context options, under the profile's and the engine's own.
_CONTEXT_DEFAULTS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "locale": "en-US",
        "timezone_id": "America/New_York",
        "accept_downloads": True,
    }
)


class PlaywrightEngine(BrowserEngine):
    """Engine wrapping ``async_playwright().start()`` lifecycle."""

    def __init__(
        self,
        scraper: BaseScraper[Any],
        browser_profile: BrowserProfile | None = None,
        browser_type: str | None = None,
        headless: bool | None = None,
        viewport: dict[str, int] | None = None,
        user_agent: str | None = None,
        locale: str | None = None,
        timezone_id: str | None = None,
        proxy: str | ProxySetting = ProxySetting.ENVIRONMENT,
        user_data_root: Path | None = None,
        headed_for: tuple[DriverRequirement, ...] = (),
    ) -> None:
        """Configure a Playwright-launched browser for ``scraper``.

        Every option left ``None`` is unset: the profile's value applies,
        then the built-in default (:data:`_DEFAULT_BROWSER_TYPE`,
        :data:`_LAUNCH_DEFAULTS`, :data:`_CONTEXT_DEFAULTS`). One that is set
        wins over the profile, on the persistent and standard paths alike.

        Args:
            scraper: The scraper the browser is launched for.
            browser_profile: Profile supplying defaults and persistent state.
            browser_type: Playwright browser name (``chromium``, ...).
            headless: Whether to launch without a visible window.
            viewport: Viewport size.
            user_agent: User-Agent override.
            locale: Context locale.
            timezone_id: Context IANA timezone.
            proxy: Proxy URL; :attr:`ProxySetting.ENVIRONMENT` launches with
                no proxy option (the browser's own system/environment
                handling); :attr:`ProxySetting.DIRECT` forces a direct
                connection (Chromium and Firefox only), over the profile's
                proxy too.
            user_data_root: Root for persistent profile directories.
            headed_for: Requirements that need a headed browser: headed by
                default, and a resolved headless raises
                :class:`~jkent.common.exceptions.ScraperConfigError`.
        """
        super().__init__(scraper, browser_profile, user_data_root, headed_for)
        self._browser_type = browser_type
        self._headless = headless
        self._viewport = viewport
        self._user_agent = user_agent
        self._locale = locale
        self._timezone_id = timezone_id
        self._proxy = proxy
        # Runtime state, set inside acquire().
        self._playwright: Playwright | None = None
        self._browser_obj: Browser | None = None
        self._browser_context: BrowserContext | None = None
        if headed_for:
            self._refuse_headless(
                self._options(launch=True, context=False)["headless"],
                explicit=headless,
            )

    @property
    def _persistent(self) -> bool:
        return (
            self._browser_profile is not None
            and self._browser_profile.persistent_context
        )

    async def _open_context(self) -> BrowserContext:
        # The driver lives as long as the browser, not the acquire: a dead
        # Node.js driver is a "Connection closed" crash too, and a restart
        # that reused it would launch into the same dead connection.
        if self._playwright is None:
            self._playwright = await async_playwright().start()
        if self._persistent:
            self._browser_context = await self._launch_persistent()
        else:
            self._browser_context = await self._launch_standard()
        return self._browser_context

    async def _close_context(self) -> None:
        # After a restart these are the rebuilt objects, not the originals.
        if self._browser_context is not None:
            await close_quietly("browser context", self._browser_context.close)
        if self._browser_obj is not None:
            await close_quietly("browser", self._browser_obj.close)
        if self._playwright is not None:
            await close_quietly("playwright", self._playwright.stop)
        self._browser_context = None
        self._browser_obj = None
        self._playwright = None

    @override
    def _check_restartable(self) -> None:
        super()._check_restartable()
        if self._persistent:
            raise TransientException(
                "Browser connection lost and restart is not available "
                "(persistent context)",
                kind=TransientKind.BROWSER_CRASH,
            )

    def _launched_browser_type(self) -> str:
        profile = self._browser_profile
        # The same precedence as layer_options: engine, profile, default.
        return (
            self._browser_type
            or (profile.browser_type if profile is not None else None)
            or _DEFAULT_BROWSER_TYPE
        )

    def _launcher(self) -> BrowserType:
        launcher: BrowserType = getattr(
            self._playwright, self._launched_browser_type()
        )
        return launcher

    def _direct_connection(
        self, from_profile: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The launch options that force a direct connection.

        Args:
            from_profile: The profile's launch options, extended rather
                than replaced.

        Returns:
            The options to set explicitly.

        Raises:
            ValueError: If the browser has no way to force one.
        """
        browser_type = self._launched_browser_type()
        if browser_type == "chromium":
            return {
                "args": [*from_profile.get("args", ()), NO_PROXY_CHROMIUM_ARG]
            }
        if browser_type == "firefox":
            return {
                "firefox_user_prefs": {
                    **from_profile.get("firefox_user_prefs", {}),
                    **NO_PROXY_FIREFOX_PREFS,
                }
            }
        raise ValueError(
            f"ProxySetting.DIRECT is not supported on {browser_type}: it has "
            "no launch option that overrides the system proxy"
        )

    def _options(self, *, launch: bool, context: bool) -> dict[str, Any]:
        """The ``launch()`` and/or context options, layered once.

        Both halves together are ``launch_persistent_context()``'s
        kwargs, so the two paths share every option and its precedence.

        Args:
            launch: Include the ``launch()`` options.
            context: Include the context options.

        Returns:
            The merged options.
        """
        profile = self._browser_profile
        default: dict[str, Any] = {}
        from_profile: dict[str, Any] = {}
        explicit: dict[str, Any] = {}
        if launch:
            default.update(_LAUNCH_DEFAULTS)
            if self._headed_for:
                default["headless"] = False
            if profile is not None:
                from_profile.update(profile.launch_options)
                if profile.channel:
                    from_profile["channel"] = profile.channel
            explicit["headless"] = self._headless
        if context:
            default.update(_CONTEXT_DEFAULTS)
            if profile is not None:
                from_profile.update(profile.context_options)
            explicit.update(
                viewport=self._viewport,
                user_agent=self._user_agent,
                locale=self._locale,
                timezone_id=self._timezone_id,
            )
        if self._proxy is not ProxySetting.ENVIRONMENT:
            # An explicit choice drops the profile's proxy from either half:
            # a context proxy would otherwise beat the browser's own. The
            # choice itself is a launch option, which the context inherits.
            from_profile.pop("proxy", None)
            if launch:
                if isinstance(self._proxy, str):
                    explicit["proxy"] = parse_proxy_for_playwright(self._proxy)
                else:
                    explicit.update(self._direct_connection(from_profile))
        return layer_options(
            default=default, profile=from_profile, explicit=explicit
        )

    async def _launch_persistent(self) -> BrowserContext:
        assert self._browser_profile is not None
        user_data_dir = self._user_data_dir(self._browser_profile.name)
        user_data_dir.mkdir(parents=True, exist_ok=True)
        context: BrowserContext = (
            await self._launcher().launch_persistent_context(
                str(user_data_dir),
                **self._options(launch=True, context=True),
            )
        )
        return context

    async def _launch_standard(self) -> BrowserContext:
        browser: Browser = await self._launcher().launch(
            **self._options(launch=True, context=False)
        )
        self._browser_obj = browser
        return await browser.new_context(
            **self._options(launch=False, context=True)
        )
