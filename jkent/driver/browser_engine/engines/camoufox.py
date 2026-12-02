"""Camoufox engine: wraps ``AsyncCamoufox`` for CF-bypass-grade stealth.

Camoufox is a custom Firefox build with anti-detection patches baked
into the binary (closed shadow-root handling, navigator/plugin shape,
WebGL/canvas/audio fingerprints, Marionette protocol cleanup, etc.).
It's driven via Playwright's Firefox API, so the yielded
``BrowserContext`` quacks like every other Playwright context.

Cloudflare's managed-challenge orchestrator passes against camoufox
where it stalls against patchright/playwright.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from camoufox.async_api import AsyncCamoufox
from typing_extensions import override

from jkent.common.scraper import ProxySetting
from jkent.driver import xvfb
from jkent.driver.browser_engine.engines.base import (
    NO_PROXY_FIREFOX_PREFS,
    BrowserEngine,
    close_quietly,
    layer_options,
    parse_proxy_for_playwright,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from playwright.async_api import BrowserContext

    from jkent.data_types import BaseScraper, DriverRequirement
    from jkent.driver.browser_engine.browser_profile import BrowserProfile

logger = logging.getLogger(__name__)

#: The Firefox prefs every camoufox launch starts from; a profile's own
#: ``firefox_user_prefs`` are merged over them, winning per key.
DEFAULT_FIREFOX_USER_PREFS: Mapping[str, Any] = MappingProxyType(
    {
        # Force new-window/new-tab requests into the current tab so a
        # target=_blank link (or a scripted window.open) can't spawn an
        # orphan tab the driver never closes — the transport reuses one
        # page per worker and has no popup lifecycle. open_newwindow=1
        # routes to the current tab; restriction=0 applies that to
        # everything, including window.open with window features.
        "browser.link.open_newwindow": 1,
        "browser.link.open_newwindow.restriction": 0,
        # Firefox renders PDFs inline via its built-in pdf.js viewer, which
        # is a navigation, not a download — so an archive click on a .PDF
        # link never fires a `download` event and `expect_download` times
        # out even though the fetch succeeds. Disable the viewer so PDFs
        # download like any other file (DOCX/DOC already do, having no
        # inline viewer). Playwright's accept_downloads then intercepts and
        # saves the download.
        "pdfjs.disabled": True,
        "browser.download.open_pdf_attachments_inline": False,
    }
)

#: Built-in ``AsyncCamoufox`` options, under the profile's ``camoufox_options``
#: and the engine's own settings.
_CAMOUFOX_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        "headless": True,
        "humanize": True,
        "locale": "en-US",
        "no_viewport": True,  # Fingerprinting-important
    }
)


class CamoufoxEngine(BrowserEngine):
    """Engine wrapping ``camoufox.async_api.AsyncCamoufox``.

    Camoufox is Firefox-only and always launches in a persistent-context
    style.  As a consequence:

    - ``browser_profile.browser_type`` / ``channel`` are ignored (warn-log).

    Profile-level ``camoufox_options`` (humanize, geoip, os, screen,
    fonts, block_images, block_webrtc, …) flow through to ``AsyncCamoufox``
    as kwargs. Like every profile option they are defaults: the engine's own
    ``headless`` / ``humanize`` / ``locale`` / ``proxy``, where set, win
    over them, and so do the settings the engine owns outright
    (``persistent_context``, ``user_data_dir``, the virtual display's
    ``env``).

    Restart is supported by tearing down the current ``AsyncCamoufox``
    context manager and entering a fresh one with the same kwargs —
    necessary because the Playwright driver's Node.js process
    occasionally crashes on Firefox page-error events (Playwright bug
    in ``pageError.location.url`` handling), and the persistent
    profile carries any ``cf_clearance`` cookies forward on restart.

    **Virtual display (Linux, headed).** Each browser gets its own Xvfb
    display, injected as ``env["DISPLAY"]``, and the context is registered in
    :mod:`jkent.driver.xvfb` so ``CloudflareHandler`` can aim ``xdotool`` at the
    right one. This isolates this browser from anything else on the host's
    display — the container's shared ``:99``, other tooling, a second engine in
    the same process — which matters because windows on one display all sit at
    0,0 with no window manager and only the topmost takes pointer input. It does
    **not** by itself make concurrent workers safe: they share this browser, and
    each of their pages is its own window on this display, so the handler also
    raises the page it means to click and serialises. See that module for why
    camoufox's own ``headless="virtual"`` is not usable here (1x1 screen, dies
    with the browser, mutates ``os.environ``).

    The display is owned by the engine's ``_session``, so it deliberately
    **outlives the browser process**: a rolling restart re-maps a window onto
    the same display, and the captured ``_launch_kwargs`` already carry its
    ``env``, so :meth:`restart_context` needs to know nothing about it.

    Auto-enabled when running headed on Linux with Xvfb present; set
    ``JKENT_VIRTUAL_DISPLAY=0`` to opt out (e.g. to watch a browser on a real
    desktop session), or pass ``virtual_display`` explicitly.
    """

    def __init__(
        self,
        scraper: BaseScraper[Any],
        browser_profile: BrowserProfile | None = None,
        headless: bool | None = None,
        locale: str | None = None,
        proxy: str | ProxySetting = ProxySetting.ENVIRONMENT,
        humanize: bool | None = None,
        virtual_display: bool | None = None,
        user_data_root: Path | None = None,
        headed_for: tuple[DriverRequirement, ...] = (),
    ) -> None:
        """Configure a Camoufox-launched browser for ``scraper``.

        ``headless``, ``locale`` and ``humanize`` left ``None`` are unset: the
        profile's ``camoufox_options`` apply, then
        :data:`_CAMOUFOX_DEFAULTS`.

        Args:
            scraper: The scraper the browser is launched for.
            browser_profile: Profile supplying defaults and persistent state.
            headless: Whether to launch without a visible window.
            locale: Context locale.
            proxy: Proxy URL; :attr:`ProxySetting.ENVIRONMENT` launches with
                no proxy option (the browser's own system/environment
                handling); :attr:`ProxySetting.DIRECT` forces a direct
                connection, over the profile's proxy too.
            humanize: Whether to enable Camoufox's humanized input.
            virtual_display: Force Xvfb on or off; ``None`` auto-detects
                (see :meth:`_wants_virtual_display`).
            user_data_root: Root for persistent profile directories.
            headed_for: Requirements that need a headed browser: headed by
                default, and a resolved headless raises
                :class:`~jkent.common.exceptions.ScraperConfigError`.
        """
        super().__init__(scraper, browser_profile, user_data_root, headed_for)
        self._headless = headless
        self._locale = locale
        self._proxy = proxy
        self._humanize = humanize
        self._cm: AsyncCamoufox | None = None
        self._launch_kwargs: dict[str, Any] = {}  # captured for restart
        self._virtual_display_requested = virtual_display
        self._display: xvfb.XvfbDisplay | None = None
        if headed_for:
            self._refuse_headless(
                self._layered()["headless"], explicit=headless
            )

    def _wants_virtual_display(self) -> bool:
        """Whether to allocate a private X display for this browser.

        Explicit argument wins, then ``JKENT_VIRTUAL_DISPLAY``, then auto:
        headed, on Linux, with Xvfb installed. Headless needs no display, and a
        non-Linux host has no Xvfb — in both cases OS-level clicking is off the
        table anyway and ``CloudflareHandler`` says so in its logs.

        Returns:
            Whether an Xvfb display should be allocated for this browser.
        """
        if self._virtual_display_requested is not None:
            return self._virtual_display_requested
        override = os.environ.get("JKENT_VIRTUAL_DISPLAY", "").strip().lower()
        if override in {"0", "false", "no", "off"}:
            return False
        if override in {"1", "true", "yes", "on"}:
            return True
        # The headless the browser will actually launch with, profile
        # included: a headed launch needs the display decided for it.
        return not self._layered()["headless"] and xvfb.supported()

    def _layered(self, **engine_owned: Any) -> dict[str, Any]:
        """The engine's settings over ``camoufox_options`` over the defaults.

        Args:
            **engine_owned: Further engine settings, applied like the rest.

        Returns:
            The merged ``AsyncCamoufox`` kwargs.
        """
        profile = self._browser_profile
        # Note: we deliberately don't forward context_options.timezone_id
        # because AsyncCamoufox passes kwargs straight through to
        # Playwright's launch_persistent_context, which doesn't accept a
        # ``timezone`` kwarg — and ``geoip=True`` (set in the camoufox
        # profile) derives a matching timezone from the IP automatically.
        from_profile = dict(profile.camoufox_options) if profile else {}
        # Merge firefox_user_prefs rather than let a profile's dict clobber
        # our tab-normalization prefs; the profile still wins per-key.
        from_profile["firefox_user_prefs"] = {
            **DEFAULT_FIREFOX_USER_PREFS,
            **(from_profile.get("firefox_user_prefs") or {}),
        }
        if self._proxy is ProxySetting.DIRECT:
            # Direct means direct: a profile's proxy is dropped too, and the
            # no-proxy pref wins over the profile's.
            from_profile.pop("proxy", None)
            from_profile["firefox_user_prefs"].update(NO_PROXY_FIREFOX_PREFS)
        return layer_options(
            default=(
                {**_CAMOUFOX_DEFAULTS, "headless": False}
                if self._headed_for
                else _CAMOUFOX_DEFAULTS
            ),
            profile=from_profile,
            explicit={
                "headless": self._headless,
                "humanize": self._humanize,
                "locale": self._locale,
                "proxy": (
                    parse_proxy_for_playwright(self._proxy)
                    if isinstance(self._proxy, str)
                    else None
                ),
                **engine_owned,
            },
        )

    def _build_launch_kwargs(self) -> dict[str, Any]:
        profile = self._browser_profile
        display = self._display.display if self._display is not None else None
        return self._layered(
            # _open_context relies on a persistent context.
            persistent_context=True,
            # An anonymous run still needs a user_data_dir for persistence.
            user_data_dir=str(
                self._user_data_dir(profile.name if profile else "camoufox")
            ),
            # Explicit env, never camoufox's virtual_display= — that assigns
            # into os.environ, which would redirect every later launch in this
            # process. Captured into _launch_kwargs, so a restart replays it.
            env=xvfb.env_for(display) if display else None,
        )

    @asynccontextmanager
    @override
    async def _session(self) -> AsyncIterator[None]:
        """Own the virtual display for the whole acquire, restarts included.

        Yields:
            ``None``, for the body of the acquire.

        Raises:
            asyncio.CancelledError: If the acquire is cancelled while the
                display is still starting; the display is reaped first.
        """
        profile = self._browser_profile
        if profile is not None and profile.channel:
            logger.warning(
                "CamoufoxEngine ignoring channel %r — camoufox bundles "
                "its own Firefox binary",
                profile.channel,
            )

        if self._wants_virtual_display():
            display = xvfb.XvfbDisplay()

            def _start() -> str:
                # Blocking (spawn + wait for the server), and so is stopping
                # a server that a failed start() left behind: keep both off
                # the loop, which other runs share.
                try:
                    return display.start()
                except BaseException:
                    display.stop()  # idempotent
                    raise

            starting = asyncio.ensure_future(asyncio.to_thread(_start))
            try:
                await asyncio.shield(starting)
            except asyncio.CancelledError:
                # The thread cannot be interrupted and may still bring a server
                # up after we are gone; stop it once start() returns.
                def _reap(fut: asyncio.Future[str]) -> None:
                    if not fut.cancelled():
                        fut.exception()  # retrieved: no "never retrieved" noise
                    fut.get_loop().run_in_executor(None, display.stop)

                starting.add_done_callback(_reap)
                raise
            except Exception:  # degrade, don't fail the run
                # A run without a private display still works; it just cannot
                # OS-click reliably with more than one browser, which
                # CloudflareHandler reports for itself.
                logger.warning(
                    "Could not allocate a virtual display; continuing without "
                    "one (OS-level clicking will use $DISPLAY if set)",
                    exc_info=True,
                )
            else:
                self._display = display

        try:
            self._launch_kwargs = self._build_launch_kwargs()
            yield
        finally:
            # After the browser, not before: the display has to outlive it (and
            # every rolling restart in between).
            if self._display is not None:
                running, self._display = self._display, None
                # Shielded: a cancelled exit must still stop the server.
                await asyncio.shield(asyncio.to_thread(running.stop))

    async def _open_context(self) -> BrowserContext:
        """Open a fresh ``AsyncCamoufox`` from the captured launch kwargs.

        Returns:
            The newly opened persistent browser context.
        """
        Path(self._launch_kwargs["user_data_dir"]).mkdir(
            parents=True, exist_ok=True
        )
        self._cm = AsyncCamoufox(**self._launch_kwargs)
        # AsyncCamoufox is typed as yielding Browser | BrowserContext, but
        # persistent_context=True always yields a BrowserContext.
        browser_context = cast("BrowserContext", await self._cm.__aenter__())
        # Re-register every time: a restart yields a *new* context object, and
        # the old one's registry entry describes a browser that no longer
        # exists. Missing this would leave CloudflareHandler clicking on the
        # shared display after the first restart.
        if self._display is not None and self._display.display:
            xvfb.register(browser_context, self._display.display)
        return browser_context

    async def _close_context(self) -> None:
        # On a restart the Node.js driver process may already be gone, so
        # __aexit__ raising is expected.
        if self._cm is not None:
            cm = self._cm
            await close_quietly(
                "camoufox", lambda: cm.__aexit__(None, None, None)
            )
        self._cm = None
