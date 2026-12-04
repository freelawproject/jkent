"""``RunBootstrapper`` — requirement-driven wiring for unified runs.

Covers transport selection, browser-profile auto-resolution from a fake
``JKENT_HOME``, STRICTLY_SERIAL capping, seed-params validation, and a
full HTTP run end-to-end through the bootstrapper (open → run → resume).
Browser transports are selected but never launched.
"""

from __future__ import annotations

import json
import logging
import signal
import sqlite3
import ssl
import subprocess
import sys
import threading
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from typing_extensions import override

from jkent.common.decorators import entry, step
from jkent.common.exceptions import ScraperConfigError
from jkent.data_types import (
    BaseScraper,
    DriverRequirement,
    ParsedData,
    ProxySetting,
    Request,
    Response,
)
from jkent.driver.browser_engine.engines import (
    CamoufoxEngine,
    PlaywrightEngine,
)
from jkent.driver.database_engine.database import (
    NotARunDatabaseError,
    init_database,
)
from jkent.driver.database_engine.enums import RunStatus
from jkent.driver.unified_driver import (
    HttpxTransport,
    PlaywrightTransport,
    RunBootstrapper,
    ScrapeRun,
    build_transport,
    resolve_browser_profile,
)
from jkent.driver.unified_driver.bootstrap import install_signal_handlers
from jkent.driver.unified_driver.bootstrap import logger as bootstrap_logger
from jkent.driver.unified_driver.wiring import RunConfig
from tests.driver.unified.conftest import HttpPageScraper
from tests.driver.unified.test_run import SpyTransport

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import (
        AsyncEngine,
        AsyncSession,
        async_sessionmaker,
    )

    from jkent.driver.database_engine.sql_manager import SQLManager
    from jkent.driver.unified_driver.transport import Transport
    from tests.servers import RouteHandler

    #: The ``serve_routes`` fixture: ``{path: handler}`` -> base URL.
    ServeRoutes = Callable[[dict[str, RouteHandler]], Awaitable[str]]

# --- Scrapers --------------------------------------------------------------


def _scraper_with(*reqs: DriverRequirement) -> BaseScraper[dict[str, Any]]:
    class _Scraper(BaseScraper[dict[str, Any]]):
        driver_requirements: ClassVar[list[DriverRequirement]] = list(reqs)

    return _Scraper()


class _NoRequestScraper(BaseScraper[dict[str, Any]]):
    """A scraper whose entry yields nothing: open() writes run metadata but
    no request rows are ever enqueued."""

    @entry(dict)
    def fetch_page(self, page_id: int) -> Generator[Request, None, None]:
        return
        yield  # pragma: no cover - makes this a generator

    @step
    def parse_page(
        self, response: Response
    ) -> Generator[ParsedData[dict[str, Any]], None, None]:
        yield ParsedData(data={"body": response.text})


class _NoArgEntryScraper(BaseScraper[dict[str, Any]]):
    """A scraper with a no-arg entry (auto-seeded without seed_params) that
    yields nothing — so open() succeeds with no requests enqueued."""

    @entry(dict)
    def start(self) -> Generator[Request, None, None]:
        return
        yield  # pragma: no cover - makes this a generator

    @step
    def parse_page(
        self, response: Response
    ) -> Generator[ParsedData[dict[str, Any]], None, None]:
        yield ParsedData(data={"body": response.text})


# --- Transport selection ----------------------------------------------------


def _launch_options(transport: PlaywrightTransport) -> dict[str, Any]:
    """The ``launch()`` options the transport's engine would pass."""
    engine = transport._build_engine()
    assert isinstance(engine, PlaywrightEngine)
    return engine._options(launch=True, context=False)


class TestBuildTransport:
    def test_http_scraper_gets_httpx_with_ssl_proxy_timeout(self) -> None:
        # Proxy and timeout are transport configuration: they live on the
        # transport the bootstrapper builds, never on the run.
        class _SslScraper(BaseScraper[dict[str, Any]]):
            _ctx = ssl.create_default_context()

            @classmethod
            @override
            def get_ssl_context(cls) -> ssl.SSLContext:
                return cls._ctx

        scraper = _SslScraper()
        transport = build_transport(
            scraper, proxy="http://proxy.example:3128", timeout=12.5
        )
        assert isinstance(transport, HttpxTransport)
        assert transport._ssl_context is scraper.get_ssl_context()
        assert transport._proxy == "http://proxy.example:3128"
        assert transport._timeout == 12.5
        # FOLLOW_REDIRECTS derives from the scraper's requirements.
        assert transport._follow_redirects is False
        assert isinstance(
            build_transport(_scraper_with(DriverRequirement.H11_HEADER_FIXES)),
            HttpxTransport,
        )

    async def test_a_run_without_a_transport_builds_the_same_httpx(
        self, tmp_path: Path
    ) -> None:
        # ScrapeRun's own default and build_transport with no run-level
        # proxy or timeout are one transport: everything else comes from
        # the scraper.
        class _Configured(_NoArgEntryScraper):
            _ctx = ssl.create_default_context()
            proxy: ClassVar[str | ProxySetting | None] = (
                "http://scraper-proxy:3128"
            )
            default_headers: ClassVar[Mapping[str, str]] = {"X-Site": "1"}

            @classmethod
            @override
            def get_ssl_context(cls) -> ssl.SSLContext:
                return cls._ctx

        scraper = _Configured()
        built = build_transport(scraper)
        run = ScrapeRun(
            scraper,
            tmp_path / "run.db",
            config=RunConfig(rate_limited=False),
        )
        await run.open()
        try:
            default = run.transport
        finally:
            await run.aclose()
        assert isinstance(built, HttpxTransport)
        assert isinstance(default, HttpxTransport)
        assert default._ssl_context is built._ssl_context is scraper._ctx
        for attr in (
            "_proxy",
            "_timeout",
            "_default_headers",
            "_follow_redirects",
        ):
            assert getattr(default, attr) == getattr(built, attr), attr

    def test_browser_reqs_get_playwright(self) -> None:
        for req in (
            DriverRequirement.JS_EVAL,
            DriverRequirement.FF_ALIKE,
            DriverRequirement.CHROME_ALIKE,
            DriverRequirement.STRICTLY_SERIAL,
        ):
            transport = build_transport(_scraper_with(req))
            assert type(transport) is PlaywrightTransport, req

    def test_browser_scraper_proxy_reaches_the_engine(self) -> None:
        # The rule HttpxTransport follows: with no proxy from the run, the
        # scraper's own applies.
        class _Proxied(BaseScraper[dict[str, Any]]):
            driver_requirements: ClassVar[list[DriverRequirement]] = [
                DriverRequirement.JS_EVAL
            ]
            proxy: ClassVar[str | ProxySetting | None] = (
                "http://scraper-proxy:3128"
            )

        transport = build_transport(_Proxied())
        assert isinstance(transport, PlaywrightTransport)
        launch = _launch_options(transport)
        assert launch["proxy"] == {"server": "http://scraper-proxy:3128"}

    @pytest.mark.parametrize(
        ("proxy", "expected_args"),
        [
            (ProxySetting.DIRECT, ["--no-proxy-server"]),
            (ProxySetting.ENVIRONMENT, None),
            (None, None),
        ],
    )
    def test_browser_proxy_setting_reaches_the_engine(
        self,
        proxy: ProxySetting | None,
        expected_args: list[str] | None,
    ) -> None:
        # DIRECT forces a direct connection; ENVIRONMENT (and no opinion,
        # on a scraper without one) launches with no proxy option at all.
        transport = build_transport(
            _scraper_with(DriverRequirement.CHROME_ALIKE), proxy=proxy
        )
        assert isinstance(transport, PlaywrightTransport)
        launch = _launch_options(transport)
        assert "proxy" not in launch
        assert launch.get("args") == expected_args

    def test_camoufox_direct_reaches_the_engine(self) -> None:
        transport = build_transport(
            _scraper_with(DriverRequirement.CFCAP_HANDLER),
            proxy=ProxySetting.DIRECT,
        )
        assert isinstance(transport, PlaywrightTransport)
        engine = transport._build_engine()
        assert isinstance(engine, CamoufoxEngine)
        kwargs = engine._build_launch_kwargs()
        assert "proxy" not in kwargs
        assert kwargs["firefox_user_prefs"]["network.proxy.type"] == 0

    def test_camoufox_reqs_get_camoufox_engine(self) -> None:
        # CFCAP and RCAP both demand the stealthy camoufox engine.
        for req in (
            DriverRequirement.CFCAP_HANDLER,
            DriverRequirement.RCAP_HANDLER,
        ):
            transport = build_transport(_scraper_with(req))
            assert type(transport) is PlaywrightTransport, req
            assert isinstance(transport._build_engine(), CamoufoxEngine), req


def _launched_headless(transport: Transport[Any]) -> bool:
    """The ``headless`` the transport's engine would launch with."""
    assert isinstance(transport, PlaywrightTransport)
    engine = transport._build_engine()
    if isinstance(engine, CamoufoxEngine):
        return engine._build_launch_kwargs()["headless"]
    assert isinstance(engine, PlaywrightEngine)
    return engine._options(launch=True, context=False)["headless"]


class TestHeadedRequirement:
    """``CFCAP_HANDLER`` runs headed: its OS click needs a browser window.

    Headed is its default, and a headless that still resolves — passed
    explicitly or set by the browser profile — fails at transport selection,
    before a browser launches. Other browser scrapers keep headless.
    """

    def test_cloudflare_defaults_headed(self) -> None:
        scraper = _scraper_with(DriverRequirement.CFCAP_HANDLER)
        assert _launched_headless(build_transport(scraper)) is False
        assert (
            _launched_headless(build_transport(scraper, headless=False))
            is False
        )

    def test_cloudflare_refuses_explicit_headless(self) -> None:
        with pytest.raises(
            ScraperConfigError, match=r"CFCAP_HANDLER.*explicitly"
        ):
            build_transport(
                _scraper_with(DriverRequirement.CFCAP_HANDLER), headless=True
            )

    async def test_cloudflare_refuses_a_headless_profile(
        self, tmp_path: Path
    ) -> None:
        profile_dir = tmp_path / "profiles" / "camoufox"
        profile_dir.mkdir(parents=True)
        (profile_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "name": "camoufox",
                    "camoufox_options": {"headless": True},
                }
            )
        )
        with pytest.raises(
            ScraperConfigError, match=r"CFCAP_HANDLER.*profile 'camoufox'"
        ):
            async with RunBootstrapper(
                _scraper_with(DriverRequirement.CFCAP_HANDLER),
                tmp_path / "run.db",
                jkent_home=tmp_path,
                setup_signal_handlers=False,
            ):
                pass  # pragma: no cover - bootstrap raises

    @pytest.mark.parametrize(
        "requirement",
        [DriverRequirement.JS_EVAL, DriverRequirement.RCAP_HANDLER],
    )
    def test_other_browser_scrapers_stay_headless(
        self, requirement: DriverRequirement
    ) -> None:
        scraper = _scraper_with(requirement)
        assert _launched_headless(build_transport(scraper)) is True
        assert _launched_headless(build_transport(scraper, headless=True))


# --- Profile resolution -----------------------------------------------------


def _write_profile(home: Path, name: str, browser_type: str) -> Path:
    profile_dir = home / "profiles" / name
    profile_dir.mkdir(parents=True)
    (profile_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": name,
                "browser_type": browser_type,
            }
        )
    )
    return profile_dir


class TestResolveBrowserProfile:
    def test_no_flavor_requirement_no_profile(self, tmp_path: Path) -> None:
        assert (
            resolve_browser_profile(
                _scraper_with(DriverRequirement.JS_EVAL), jkent_home=tmp_path
            )
            is None
        )

    def test_ff_alike_resolves_firefox(self, tmp_path: Path) -> None:
        _write_profile(tmp_path, "firefox", "firefox")
        profile = resolve_browser_profile(
            _scraper_with(DriverRequirement.FF_ALIKE), jkent_home=tmp_path
        )
        assert profile is not None
        assert profile.name == "firefox"

    def test_chrome_alike_resolves_chrome(self, tmp_path: Path) -> None:
        _write_profile(tmp_path, "chrome", "chromium")
        profile = resolve_browser_profile(
            _scraper_with(DriverRequirement.CHROME_ALIKE), jkent_home=tmp_path
        )
        assert profile is not None
        assert profile.name == "chrome"

    def test_cfcap_wins_over_flavors(self, tmp_path: Path) -> None:
        _write_profile(tmp_path, "camoufox", "firefox")
        _write_profile(tmp_path, "firefox", "firefox")
        profile = resolve_browser_profile(
            _scraper_with(
                DriverRequirement.CFCAP_HANDLER, DriverRequirement.FF_ALIKE
            ),
            jkent_home=tmp_path,
        )
        assert profile is not None
        assert profile.name == "camoufox"

    def test_rcap_wins_over_flavors(self, tmp_path: Path) -> None:
        _write_profile(tmp_path, "camoufox", "firefox")
        _write_profile(tmp_path, "firefox", "firefox")
        profile = resolve_browser_profile(
            _scraper_with(
                DriverRequirement.RCAP_HANDLER, DriverRequirement.FF_ALIKE
            ),
            jkent_home=tmp_path,
        )
        assert profile is not None
        assert profile.name == "camoufox"

    def test_missing_profile_warns_and_returns_none(
        self, tmp_path: Path
    ) -> None:
        # Unlike the CLI (hard error), unified engines run profile-less.
        assert (
            resolve_browser_profile(
                _scraper_with(DriverRequirement.FF_ALIKE), jkent_home=tmp_path
            )
            is None
        )

    def test_rejected_manifest_propagates(self, tmp_path: Path) -> None:
        """A profile that exists but is rejected stops the run.

        Running profile-less is right when there is no profile; when there
        is one the scraper asked for, launching without it drops the
        fingerprint it exists to carry.
        """
        profile_dir = _write_profile(tmp_path, "chrome", "chromium")
        manifest = profile_dir / "manifest.json"
        raw = json.loads(manifest.read_text())
        raw["protocol_params"] = {"assistantMode": True, "cdpPort": "auto"}
        manifest.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="protocol_params"):
            resolve_browser_profile(
                _scraper_with(DriverRequirement.CHROME_ALIKE),
                jkent_home=tmp_path,
            )


# --- Constructor validation -------------------------------------------------


class TestValidation:
    async def test_seed_params_rejected_on_existing_db(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "run.db"
        async with RunBootstrapper(
            HttpPageScraper(),
            db_path,
            setup_signal_handlers=False,
            config=RunConfig(
                seed_params=[{"fetch_page": {"page_id": 1}}],
                rate_limited=False,
            ),
        ):
            pass

        with pytest.raises(ValueError, match="recreate the run database"):
            async with RunBootstrapper(
                HttpPageScraper(),
                db_path,
                setup_signal_handlers=False,
                config=RunConfig(
                    seed_params=[{"fetch_page": {"page_id": 2}}],
                    rate_limited=False,
                ),
            ):
                pass

    async def test_seed_params_allowed_when_db_has_metadata_no_requests(
        self, tmp_path: Path
    ) -> None:
        # A fresh run that opened (writing run metadata) but enqueued no
        # requests — e.g. it died before seeding — must still be retryable
        # with the same seed_params. The guard gates on request rows, not on
        # metadata existence (which open() writes before any seeding).
        db_path = tmp_path / "run.db"
        async with RunBootstrapper(
            _NoRequestScraper(),
            db_path,
            setup_signal_handlers=False,
            config=RunConfig(
                seed_params=[{"fetch_page": {"page_id": 1}}],
                rate_limited=False,
            ),
        ):
            pass

        # Re-running with the *same* seed_params must not raise: the DB has
        # metadata but zero requests.
        async with RunBootstrapper(
            _NoRequestScraper(),
            db_path,
            setup_signal_handlers=False,
            config=RunConfig(
                seed_params=[{"fetch_page": {"page_id": 1}}],
                rate_limited=False,
            ),
        ):
            pass

    async def test_seed_params_allowed_on_an_empty_file(
        self, tmp_path: Path
    ) -> None:
        # A 0-byte file (a placeholder, say) holds no run, so seeding it is a
        # fresh run — the guard must not try to open it as an existing one.
        db_path = tmp_path / "run.db"
        db_path.touch()
        async with RunBootstrapper(
            HttpPageScraper(),
            db_path,
            setup_signal_handlers=False,
            config=RunConfig(
                seed_params=[{"fetch_page": {"page_id": 1}}],
                rate_limited=False,
            ),
        ):
            pass

    async def test_seed_params_guard_refuses_a_foreign_sqlite_file(
        self, tmp_path: Path
    ) -> None:
        # The guard only reads: pointed at some other SQLite file it refuses
        # it instead of migrating the run schema into it.
        db_path = tmp_path / "other.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE notes (body TEXT)")
        conn.close()
        with pytest.raises(NotARunDatabaseError):
            async with RunBootstrapper(
                HttpPageScraper(),
                db_path,
                setup_signal_handlers=False,
                config=RunConfig(
                    seed_params=[{"fetch_page": {"page_id": 1}}],
                    rate_limited=False,
                ),
            ):
                pass
        with sqlite3.connect(db_path) as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        conn.close()
        assert tables == [("notes",)]

    async def test_same_seed_params_retry_after_a_failed_open(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A first open whose transport won't come up seeds nothing, so the
        # identical command run again is a fresh run, not a reseed.
        db_path = tmp_path / "run.db"
        config = RunConfig(
            seed_params=[{"fetch_page": {"page_id": 1}}], rate_limited=False
        )
        refusing = SpyTransport()

        async def refuse() -> None:
            raise RuntimeError("browser failed to launch")

        monkeypatch.setattr(refusing, "open", refuse)
        with pytest.raises(RuntimeError, match="failed to launch"):
            async with RunBootstrapper(
                HttpPageScraper(),
                db_path,
                setup_signal_handlers=False,
                transport=refusing,
                config=config,
            ):
                pass

        async with RunBootstrapper(
            HttpPageScraper(),
            db_path,
            setup_signal_handlers=False,
            transport=SpyTransport(),
            config=config,
        ) as run:
            assert await run.db.count_all_requests() == 1

    async def test_browser_transport_and_run_share_one_db_handle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A browser transport writes incidentals to the run database, so it
        # must hold the run's own manager: two managers on the one file would
        # carry two write locks — each serializing only its own writers — and
        # their connections would collide as independent SQLite writers
        # (transport incidentals vs. the run's dequeue). One engine is opened
        # on the file, and its folder is created first.
        class _BrowserScraper(_NoArgEntryScraper):
            driver_requirements: ClassVar[list[DriverRequirement]] = [
                DriverRequirement.JS_EVAL
            ]

        class _DbSpyTransport(SpyTransport):
            """Holds a db the way PlaywrightTransport does."""

            def __init__(self, db: SQLManager | None) -> None:
                super().__init__()
                self.db = db

            @override
            def bind_run_db(self, db: SQLManager) -> None:
                if self.db is None:
                    self.db = db

        transports: list[_DbSpyTransport] = []

        def _fake_build_transport(
            _scraper: Any, **kwargs: Any
        ) -> _DbSpyTransport:
            transports.append(_DbSpyTransport(kwargs.get("db")))
            return transports[-1]

        monkeypatch.setattr(
            "jkent.driver.unified_driver.bootstrap.build_transport",
            _fake_build_transport,
        )
        engines: list[Path] = []

        async def _counting_init_database(
            db_path: Path, **kwargs: Any
        ) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
            engines.append(db_path)
            return await init_database(db_path, **kwargs)

        for module in ("bootstrap", "run"):
            monkeypatch.setattr(
                f"jkent.driver.unified_driver.{module}.init_database",
                _counting_init_database,
                raising=False,
            )
        db_path = tmp_path / "missing" / "run.db"
        bootstrapper = RunBootstrapper(
            _BrowserScraper(),
            db_path,
            setup_signal_handlers=False,
            config=RunConfig(rate_limited=False),
        )
        run = await bootstrapper.bootstrap()
        try:
            [transport] = transports
            assert transport.db is run.db
            assert engines == [db_path]
        finally:
            await bootstrapper.aclose()
        assert db_path.exists()

    async def test_the_proxy_setting_reaches_the_browser_transport(
        self, tmp_path: Path
    ) -> None:
        # A caller can override a scraper's proxy with DIRECT.
        class _Proxied(_NoArgEntryScraper):
            driver_requirements: ClassVar[list[DriverRequirement]] = [
                DriverRequirement.JS_EVAL
            ]
            proxy: ClassVar[str | ProxySetting | None] = (
                "http://scraper-proxy:3128"
            )

        bootstrapper = RunBootstrapper(
            _Proxied(),
            tmp_path / "run.db",
            proxy=ProxySetting.DIRECT,
            setup_signal_handlers=False,
        )
        try:
            transport = await bootstrapper._select_transport()
            assert isinstance(transport, PlaywrightTransport)
            launch = _launch_options(transport)
        finally:
            await bootstrapper.aclose()
        assert "proxy" not in launch
        assert launch["args"] == ["--no-proxy-server"]

    async def test_http_scraper_builds_its_own_db_handle(
        self, tmp_path: Path
    ) -> None:
        # ScrapeRun opens (and disposes) the only handle on the file.
        bootstrapper = RunBootstrapper(
            _NoArgEntryScraper(),
            tmp_path / "run.db",
            setup_signal_handlers=False,
            config=RunConfig(rate_limited=False),
        )
        run = await bootstrapper.bootstrap()
        try:
            assert run._owns_engine is True
        finally:
            await bootstrapper.aclose()

    async def test_http_run_creates_a_missing_db_folder(
        self, tmp_path: Path
    ) -> None:
        # The run database's folder is created on the HTTP path too.
        db_path = tmp_path / "missing" / "run.db"
        async with RunBootstrapper(
            _NoArgEntryScraper(),
            db_path,
            setup_signal_handlers=False,
            config=RunConfig(rate_limited=False),
        ):
            pass
        assert db_path.exists()

    async def test_strictly_serial_caps_workers(self, tmp_path: Path) -> None:
        # The bootstrapper passes the worker count straight through;
        # ScrapeRun's constructor is the single STRICTLY_SERIAL enforcement
        # site. Pin that a serial scraper bootstrapped with 4 workers still
        # ends up serial.
        class _SerialScraper(HttpPageScraper):
            driver_requirements: ClassVar[list[DriverRequirement]] = [
                DriverRequirement.STRICTLY_SERIAL
            ]

        bootstrapper = RunBootstrapper(
            _SerialScraper(),
            tmp_path / "run.db",
            transport=HttpxTransport(),
            setup_signal_handlers=False,
            config=RunConfig(
                seed_params=[{"fetch_page": {"page_id": 1}}],
                num_workers=4,
                rate_limited=False,
            ),
        )
        run = await bootstrapper.bootstrap()
        try:
            assert run.config.num_workers == 1
        finally:
            await bootstrapper.aclose()

    async def test_second_bootstrap_is_refused(self, tmp_path: Path) -> None:
        bootstrapper = RunBootstrapper(
            _NoArgEntryScraper(),
            tmp_path / "run.db",
            transport=HttpxTransport(),
            setup_signal_handlers=False,
        )
        await bootstrapper.bootstrap()
        try:
            with pytest.raises(RuntimeError, match="already open"):
                await bootstrapper.bootstrap()
        finally:
            await bootstrapper.aclose()

    @pytest.mark.parametrize(
        "signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"]
    )
    async def test_signal_handlers_route_to_stop_and_are_restored(
        self, tmp_path: Path, signum: signal.Signals
    ) -> None:
        # Signals are process-wide state and belong to the entry point: the
        # bootstrapper installs them after the run opens and puts back the
        # handlers it found on aclose, so a bare ScrapeRun never touches them.
        def sentinel(_signum: int, _frame: Any) -> None:
            raise AssertionError("sentinel handler must not fire")

        before = {
            sig: signal.getsignal(sig)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        for sig in before:
            signal.signal(sig, sentinel)
        bootstrapper = RunBootstrapper(
            _NoArgEntryScraper(),
            tmp_path / "run.db",
            transport=SpyTransport(),
            setup_signal_handlers=True,
            config=RunConfig(rate_limited=False),
        )
        try:
            run = await bootstrapper.bootstrap()
            handler = signal.getsignal(signum)
            assert handler is not sentinel
            assert callable(handler)
            handler(signum, None)
            assert run.stop_event.is_set()
            await bootstrapper.aclose()
            assert signal.getsignal(signal.SIGINT) is sentinel
            assert signal.getsignal(signal.SIGTERM) is sentinel
        finally:
            await bootstrapper.aclose()
            for sig, prior in before.items():
                signal.signal(sig, prior)


# --- End-to-end over HTTP ---------------------------------------------------


@pytest.fixture
async def page_server_url(serve_routes: ServeRoutes) -> str:
    async def handle_page(request: web.Request) -> web.Response:
        return web.Response(text=f"page-{request.match_info['n']}")

    return await serve_routes({"/page/{n}": handle_page})


def _results(db_path: Path) -> list[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return [
            r[0]
            for r in conn.execute(
                "SELECT json_extract(data_json, '$.body') FROM results"
            ).fetchall()
        ]
    finally:
        conn.close()


async def test_http_run_end_to_end_with_resume(
    page_server_url: str, tmp_path: Path
) -> None:
    db_path = tmp_path / "run.db"

    def make_scraper() -> HttpPageScraper:
        scraper = HttpPageScraper()
        scraper.base = page_server_url
        return scraper

    async with RunBootstrapper(
        make_scraper(),
        db_path,
        setup_signal_handlers=False,
        config=RunConfig(
            seed_params=[{"fetch_page": {"page_id": 1}}], rate_limited=False
        ),
    ) as run:
        await run.run()
    assert sorted(_results(db_path)) == ["page-1"]

    # Resume takes no params and re-fetches nothing already done.
    async with RunBootstrapper(
        make_scraper(),
        db_path,
        setup_signal_handlers=False,
        config=RunConfig(rate_limited=False),
    ) as run:
        await run.run()
    assert sorted(_results(db_path)) == ["page-1"]


# --- Real signals, in a subprocess ------------------------------------------

#: Runs a slow 40-page HTTP scrape under a bootstrapper that owns the
#: signals, prints ``READY`` once the run starts, and reports how it ended.
_SIGNAL_CHILD = """
import asyncio, json, signal, sqlite3, sys
from pathlib import Path

from aiohttp import web

from jkent.driver.database_engine.sql_manager import SQLManager
from jkent.driver.unified_driver import RunBootstrapper
from jkent.driver.unified_driver.wiring import RunConfig, RunHooks
from tests.driver.unified.conftest import HttpPageScraper
from tests.servers import start_app

fired = []


def sentinel(signum, _frame):
    fired.append(signum)


for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, sentinel)


async def main(db_path):
    async def page(_request):
        await asyncio.sleep(0.2)
        return web.Response(text="page")

    app = web.Application()
    app.router.add_get("/page/{n}", page)
    server = await start_app(app)
    scraper = HttpPageScraper()
    scraper.base = server.base_url

    async def on_run_start(_name):
        print("READY", flush=True)

    try:
        async with RunBootstrapper(
            scraper,
            db_path,
            config=RunConfig(
                seed_params=[
                    {"fetch_page": {"page_id": n}} for n in range(40)
                ],
                rate_limited=False,
            ),
            hooks=RunHooks(on_run_start=on_run_start),
        ) as run:
            await run.run()
    finally:
        await server.aclose()
    async with SQLManager.open(db_path) as sql:
        status = (await sql.get_run_metadata()).status
    conn = sqlite3.connect(db_path)
    (results,) = conn.execute("SELECT COUNT(*) FROM results").fetchone()
    conn.close()
    print(json.dumps({
        "status": status.name,
        "results": results,
        "restored": all(
            signal.getsignal(s) is sentinel
            for s in (signal.SIGINT, signal.SIGTERM)
        ),
        "fired": fired,
    }), flush=True)


asyncio.run(main(Path(sys.argv[1])))
"""


@pytest.mark.parametrize(
    "signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"]
)
def test_signal_during_run_stops_it_interrupted(
    tmp_path: Path, signum: signal.Signals
) -> None:
    """A signal mid-run stops it as INTERRUPTED and restores the handlers."""
    proc = subprocess.Popen(
        [sys.executable, "-c", _SIGNAL_CHILD, str(tmp_path / "run.db")],
        cwd=Path(__file__).resolve().parents[3],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        proc.send_signal(signum)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 0, err
    report = json.loads(out.strip().splitlines()[-1])
    assert report["status"] == RunStatus.INTERRUPTED.name
    assert report["results"] < 40
    assert report["restored"] is True
    assert report["fired"] == []


#: Opens a run under a bootstrapper that owns the signals and waits on its
#: stop event with only a 30s timer pending, then reports how long the wait
#: took after ``READY``.
_SLEEPING_SIGNAL_CHILD = """
import asyncio, json, sys, time
from pathlib import Path

from jkent.driver.unified_driver import RunBootstrapper
from jkent.driver.unified_driver.wiring import RunConfig
from tests.driver.unified.test_bootstrap import _NoArgEntryScraper
from tests.driver.unified.test_run import SpyTransport


async def main(db_path):
    async with RunBootstrapper(
        _NoArgEntryScraper(),
        db_path,
        transport=SpyTransport(),
        config=RunConfig(rate_limited=False),
    ) as run:
        print("READY", flush=True)
        start = time.monotonic()
        await asyncio.wait_for(run.stop_event.wait(), timeout=30)
        print(json.dumps({"waited": time.monotonic() - start}), flush=True)


asyncio.run(main(Path(sys.argv[1])))
"""


def test_signal_wakes_a_loop_waiting_on_a_long_timer(tmp_path: Path) -> None:
    """A signal stops the run promptly, not at the loop's next timer.

    A handler that only sets the stop event schedules its waiters without
    waking the selector, so they sit until whatever timer the loop is
    sleeping on fires.
    """
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _SLEEPING_SIGNAL_CHILD,
            str(tmp_path / "run.db"),
        ],
        cwd=Path(__file__).resolve().parents[3],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 0, err
    report = json.loads(out.strip().splitlines()[-1])
    assert report["waited"] < 5


def test_install_signal_handlers_off_main_thread_is_a_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off the main thread nothing is installed and ``None`` comes back."""
    calls: list[Any] = []
    real = signal.signal

    def spy(signum: int, handler: Any) -> Any:
        calls.append(signum)
        return real(signum, handler)

    monkeypatch.setattr(signal, "signal", spy)
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    result: list[Any] = []
    worker = threading.Thread(
        target=lambda: result.append(install_signal_handlers(MagicMock()))
    )
    worker.start()
    worker.join()

    assert result == [None]
    assert calls == []
    assert {
        s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)
    } == before


def test_install_signal_handlers_off_main_thread_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run whose SIGINT/SIGTERM will not stop it says so, rather than
    leaving the operator to find out at Ctrl-C."""
    worker = threading.Thread(
        target=lambda: install_signal_handlers(MagicMock())
    )
    with caplog.at_level(logging.WARNING, logger=bootstrap_logger.name):
        worker.start()
        worker.join()

    assert any(
        r.levelno == logging.WARNING and "main thread" in r.getMessage()
        for r in caplog.records
    )


def test_install_signal_handlers_refused_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Where the platform refuses a handler, the refusal is logged too."""
    real = signal.signal

    def refuse(signum: int, handler: Any) -> Any:
        if signum == signal.SIGTERM:
            raise ValueError("refused")
        return real(signum, handler)

    monkeypatch.setattr(signal, "signal", refuse)
    before = signal.getsignal(signal.SIGINT)
    with caplog.at_level(logging.WARNING, logger=bootstrap_logger.name):
        assert install_signal_handlers(MagicMock()) is None

    assert signal.getsignal(signal.SIGINT) == before
    assert any(
        r.levelno == logging.WARNING and "refused" in r.getMessage()
        for r in caplog.records
    )
