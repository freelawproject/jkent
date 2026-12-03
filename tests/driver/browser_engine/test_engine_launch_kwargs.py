"""What each engine hands its launcher: profile options, channel, proxy, dirs.

The Playwright driver and ``AsyncCamoufox`` are replaced by recorders, so no
browser is launched; the run's browser-data root is ``tmp_path``, so the
persistent user-data dir lands there.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from jkent.common.exceptions import (
    ScraperConfigError,
    TransientException,
    TransientKind,
)
from jkent.data_types import BaseScraper, DriverRequirement, ProxySetting
from jkent.driver import xvfb
from jkent.driver.browser_engine.browser_profile import BrowserProfile
from jkent.driver.browser_engine.engines.camoufox import (
    DEFAULT_FIREFOX_USER_PREFS,
    CamoufoxEngine,
)
from jkent.driver.browser_engine.engines.playwright import PlaywrightEngine

_PROXY = "http://us%40er:pw@proxy.example:3128"
_PROXY_DICT = {
    "server": "http://proxy.example:3128",
    "username": "us@er",
    "password": "pw",
}


class _Scraper(BaseScraper[dict[str, Any]]):
    pass


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """The run's browser-data root (``<run db>.browser-data``)."""
    return tmp_path / "run.db.browser-data"


def _profile(**overrides: Any) -> BrowserProfile:
    fields: dict[str, Any] = {
        "profile_dir": Path("/nonexistent"),
        "schema_version": 1,
        "name": "ff",
        "description": "",
        "browser_type": "firefox",
        "channel": None,
        "persistent_context": False,
    }
    fields.update(overrides)
    return BrowserProfile(**fields)


class _Browser:
    def __init__(self) -> None:
        self.context_kwargs: dict[str, Any] | None = None

    async def new_context(self, **kwargs: Any) -> str:
        self.context_kwargs = kwargs
        return "context"


class _Launcher:
    def __init__(self) -> None:
        self.browser = _Browser()
        self.launch_kwargs: dict[str, Any] | None = None
        self.persistent: tuple[str, dict[str, Any]] | None = None

    async def launch(self, **kwargs: Any) -> _Browser:
        self.launch_kwargs = kwargs
        return self.browser

    async def launch_persistent_context(
        self, user_data_dir: str, **kwargs: Any
    ) -> _PersistentContext:
        self.persistent = (user_data_dir, kwargs)
        return _PersistentContext()


class _PersistentContext:
    async def close(self) -> None:
        return None


class _FakePlaywright:
    def __init__(self) -> None:
        self.chromium = _Launcher()
        self.firefox = _Launcher()
        self.webkit = _Launcher()

    async def stop(self) -> None:
        return None


def _playwright_engine(
    **kwargs: Any,
) -> tuple[PlaywrightEngine, _FakePlaywright]:
    engine = PlaywrightEngine(_Scraper(), **kwargs)
    fake = _FakePlaywright()
    engine._playwright = fake  # type: ignore[assignment]
    return engine, fake


#: Marks a profile that leaves an option out.
_ABSENT: Any = object()


def _expected(explicit: Any, from_profile: Any, default: Any) -> Any:
    """The one precedence rule: explicit > profile > built-in default."""
    if explicit is not None:
        return explicit
    if from_profile is not _ABSENT:
        return from_profile
    return default


def _stated(name: str, from_profile: Any) -> dict[str, Any]:
    """The profile options stating ``from_profile`` for ``name``, if any."""
    return {} if from_profile is _ABSENT else {name: from_profile}


def _layer_cases(
    options: dict[str, tuple[Any, tuple[Any, ...]]],
) -> list[tuple[str, Any, Any, Any]]:
    """Every (option, explicit, profile, default) over each option's values.

    ``explicit`` is ``None`` (unset) or one of the values; the profile leaves
    the option out or states one of them. ``_ABSENT`` as a default means the
    launcher is handed nothing for it.
    """
    return [
        (name, explicit, from_profile, default)
        for name, (default, values) in options.items()
        for explicit in (None, *values)
        for from_profile in (_ABSENT, *values)
    ]


#: Playwright engine options a profile can also state: built-in default, and
#: two values to set it to.
_PLAYWRIGHT_OPTIONS: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "headless": (True, (True, False)),
    "locale": ("en-US", ("fr-FR", "de-DE")),
    "timezone_id": ("America/New_York", ("Europe/Paris", "UTC")),
    "viewport": (
        _ABSENT,
        ({"width": 800, "height": 600}, {"width": 1024, "height": 768}),
    ),
    "user_agent": (_ABSENT, ("UA/engine", "UA/profile")),
}


class TestPlaywrightPrecedence:
    """Profiles are defaults: what the engine was given wins, on both paths."""

    @pytest.mark.parametrize("persistent", [False, True])
    @pytest.mark.parametrize(
        ("name", "explicit", "from_profile", "default"),
        _layer_cases(_PLAYWRIGHT_OPTIONS),
    )
    async def test_engine_over_profile_over_default(
        self,
        root: Path,
        persistent: bool,
        name: str,
        explicit: Any,
        from_profile: Any,
        default: Any,
    ) -> None:
        layer = "launch_options" if name == "headless" else "context_options"
        stated = _stated(name, from_profile)
        engine, fake = _playwright_engine(
            browser_profile=_profile(
                persistent_context=persistent, **{layer: stated}
            ),
            user_data_root=root,
            **{name: explicit},
        )
        await engine._open_context()
        launcher = fake.firefox
        if persistent:
            assert launcher.persistent is not None
            kwargs = launcher.persistent[1]
        elif name == "headless":
            kwargs = launcher.launch_kwargs
        else:
            kwargs = launcher.browser.context_kwargs
        assert kwargs is not None
        assert kwargs.get(name, _ABSENT) == _expected(
            explicit, from_profile, default
        )

    async def test_persistent_profile_value_beats_any_default(
        self, root: Path
    ) -> None:
        """One launch call: a profile's launch option outranks every default."""
        engine, fake = _playwright_engine(
            browser_profile=_profile(
                persistent_context=True, launch_options={"locale": "de-DE"}
            ),
            user_data_root=root,
        )
        await engine._open_context()
        assert fake.firefox.persistent is not None
        assert fake.firefox.persistent[1]["locale"] == "de-DE"

    @pytest.mark.parametrize("persistent", [False, True])
    @pytest.mark.parametrize("explicit", [None, "chromium", "webkit"])
    @pytest.mark.parametrize("from_profile", [None, "firefox", "webkit"])
    async def test_browser_type(
        self,
        root: Path,
        persistent: bool,
        explicit: str | None,
        from_profile: str | None,
    ) -> None:
        """A profile without a ``browser_type`` has no opinion on it."""
        engine, fake = _playwright_engine(
            browser_profile=_profile(
                persistent_context=persistent, browser_type=from_profile
            ),
            browser_type=explicit,
            user_data_root=root,
        )
        await engine._open_context()
        chosen = explicit or from_profile or "chromium"
        for name in ("chromium", "firefox", "webkit"):
            launcher = getattr(fake, name)
            launched = launcher.persistent or launcher.launch_kwargs
            assert (launched is not None) == (name == chosen), name


#: Camoufox engine options a profile's ``camoufox_options`` can also state.
_CAMOUFOX_OPTIONS: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "headless": (True, (True, False)),
    "humanize": (True, (True, False)),
    "locale": ("en-US", ("fr-FR", "de-DE")),
}


class TestCamoufoxPrecedence:
    """``camoufox_options`` are defaults the engine's settings override."""

    @pytest.mark.parametrize(
        ("name", "explicit", "from_profile", "default"),
        _layer_cases(_CAMOUFOX_OPTIONS),
    )
    def test_engine_over_profile_over_default(
        self,
        root: Path,
        name: str,
        explicit: Any,
        from_profile: Any,
        default: Any,
    ) -> None:
        stated = _stated(name, from_profile)
        kwargs = CamoufoxEngine(
            _Scraper(),
            browser_profile=_profile(camoufox_options=stated),
            user_data_root=root,
            **{name: explicit},
        )._build_launch_kwargs()
        assert kwargs[name] == _expected(explicit, from_profile, default)

    @pytest.mark.parametrize("explicit", [None, True, False])
    @pytest.mark.parametrize("from_profile", [_ABSENT, True, False])
    def test_display_follows_the_launched_headless(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        explicit: bool | None,
        from_profile: Any,
    ) -> None:
        """Xvfb is allocated exactly when the browser will launch headed."""
        monkeypatch.delenv("JKENT_VIRTUAL_DISPLAY", raising=False)
        monkeypatch.setattr(xvfb, "supported", lambda: True)
        stated = _stated("headless", from_profile)
        engine = CamoufoxEngine(
            _Scraper(),
            browser_profile=_profile(camoufox_options=stated),
            headless=explicit,
            user_data_root=root,
        )
        headless = engine._build_launch_kwargs()["headless"]
        assert headless is _expected(explicit, from_profile, True)
        assert engine._wants_virtual_display() is not headless

    def test_engine_owned_settings_win_over_the_profile(
        self, root: Path
    ) -> None:
        """The engine's own display env and persistent context always apply."""
        engine = CamoufoxEngine(
            _Scraper(),
            browser_profile=_profile(
                camoufox_options={
                    "persistent_context": False,
                    "env": {"DISPLAY": ":99"},
                    "user_data_dir": "/elsewhere",
                }
            ),
            user_data_root=root,
        )
        engine._display = xvfb.XvfbDisplay()
        engine._display._display = ":7"  # as if started
        kwargs = engine._build_launch_kwargs()
        assert kwargs["persistent_context"] is True
        assert kwargs["env"]["DISPLAY"] == ":7"
        assert kwargs["user_data_dir"] == str(root / "ff")

    def test_profile_env_applies_without_a_display(self, root: Path) -> None:
        kwargs = CamoufoxEngine(
            _Scraper(),
            browser_profile=_profile(camoufox_options={"env": {"A": "1"}}),
            user_data_root=root,
        )._build_launch_kwargs()
        assert kwargs["env"] == {"A": "1"}


class TestHeadedRequired:
    """A scraper that needs a window defaults headed and refuses headless.

    ``headed_for`` names the requirements behind it (``CFCAP_HANDLER``'s OS
    click). The precedence rule is unchanged, only the built-in default
    flips; a headless that still wins, from the engine's own setting or the
    profile's, is a configuration error raised before anything launches.
    """

    @staticmethod
    def _headless(engine_name: str, explicit: Any, from_profile: Any) -> bool:
        stated = _stated("headless", from_profile)
        if engine_name == "camoufox":
            return CamoufoxEngine(
                _Scraper(),
                browser_profile=_profile(camoufox_options=stated),
                headless=explicit,
                headed_for=(DriverRequirement.CFCAP_HANDLER,),
            )._build_launch_kwargs()["headless"]
        return PlaywrightEngine(
            _Scraper(),
            browser_profile=_profile(launch_options=stated),
            headless=explicit,
            headed_for=(DriverRequirement.CFCAP_HANDLER,),
        )._options(launch=True, context=False)["headless"]

    @pytest.mark.parametrize("engine_name", ["camoufox", "playwright"])
    @pytest.mark.parametrize("explicit", [None, True, False])
    @pytest.mark.parametrize("from_profile", [_ABSENT, True, False])
    def test_headed_by_default_and_headless_refused(
        self, engine_name: str, explicit: Any, from_profile: Any
    ) -> None:
        if _expected(explicit, from_profile, False):
            source = "explicitly" if explicit else "browser profile 'ff'"
            with pytest.raises(ScraperConfigError) as raised:
                self._headless(engine_name, explicit, from_profile)
            assert "CFCAP_HANDLER" in str(raised.value)
            assert source in str(raised.value)
        else:
            assert self._headless(engine_name, explicit, from_profile) is False

    @pytest.mark.parametrize("explicit", [None, True])
    def test_unrequired_keeps_the_headless_default(
        self, explicit: bool | None
    ) -> None:
        assert CamoufoxEngine(
            _Scraper(), headless=explicit
        )._build_launch_kwargs()["headless"]
        assert PlaywrightEngine(_Scraper(), headless=explicit)._options(
            launch=True, context=False
        )["headless"]


class TestPlaywrightStandardLaunch:
    async def test_no_profile_uses_constructor_settings(self) -> None:
        engine, fake = _playwright_engine(
            browser_type="webkit",
            headless=False,
            viewport={"width": 800, "height": 600},
            user_agent="UA/1",
            locale="fr-FR",
            timezone_id="Europe/Paris",
        )
        assert await engine._open_context() == "context"
        launcher = fake.webkit
        assert launcher.launch_kwargs == {"headless": False}
        assert launcher.browser.context_kwargs == {
            "viewport": {"width": 800, "height": 600},
            "locale": "fr-FR",
            "timezone_id": "Europe/Paris",
            "accept_downloads": True,
            "user_agent": "UA/1",
        }
        assert engine._browser_obj is launcher.browser

    async def test_user_agent_is_omitted_when_unset(self) -> None:
        engine, fake = _playwright_engine()
        await engine._open_context()
        assert "user_agent" not in fake.chromium.browser.context_kwargs  # type: ignore[operator]

    async def test_profile_options_channel_and_proxy_reach_the_launcher(
        self,
    ) -> None:
        profile = _profile(
            channel="chrome",
            launch_options={"slow_mo": 5, "headless": True},
            context_options={"locale": "de-DE", "color_scheme": "dark"},
        )
        engine, fake = _playwright_engine(
            browser_profile=profile,
            headless=False,
            proxy=_PROXY,
        )
        await engine._open_context()
        launcher = fake.firefox  # the profile's browser_type
        assert fake.chromium.launch_kwargs is None
        assert launcher.launch_kwargs == {
            "headless": False,  # the engine's own setting wins
            "slow_mo": 5,
            "channel": "chrome",
            "proxy": _PROXY_DICT,
        }
        context_kwargs = launcher.browser.context_kwargs
        assert context_kwargs is not None
        assert context_kwargs["locale"] == "de-DE"
        assert context_kwargs["color_scheme"] == "dark"


class TestPlaywrightPersistentLaunch:
    async def test_kwargs_and_user_data_dir(self, root: Path) -> None:
        profile = _profile(
            name="ff-alike",
            persistent_context=True,
            channel="firefox-beta",
            launch_options={"slow_mo": 5},
            context_options={"locale": "de-DE"},
        )
        engine, fake = _playwright_engine(
            browser_profile=profile,
            headless=False,
            proxy=_PROXY,
            user_data_root=root,
        )
        assert isinstance(await engine._open_context(), _PersistentContext)
        assert fake.firefox.launch_kwargs is None
        assert fake.firefox.persistent is not None
        user_data_dir, kwargs = fake.firefox.persistent
        assert user_data_dir == str(root / "ff-alike")
        assert (root / "ff-alike").is_dir()
        assert kwargs == {
            "slow_mo": 5,
            "locale": "de-DE",
            "timezone_id": "America/New_York",
            "accept_downloads": True,
            "headless": False,
            "channel": "firefox-beta",
            "proxy": _PROXY_DICT,
        }

    async def test_no_channel_or_proxy_leaves_them_out(
        self, root: Path
    ) -> None:
        engine, fake = _playwright_engine(
            browser_profile=_profile(persistent_context=True),
            user_data_root=root,
        )
        await engine._open_context()
        assert fake.firefox.persistent is not None
        _, kwargs = fake.firefox.persistent
        assert kwargs == {
            "headless": True,
            "locale": "en-US",
            "timezone_id": "America/New_York",
            "accept_downloads": True,
        }

    def test_persistent_engine_refuses_restart(self) -> None:
        engine, _ = _playwright_engine(
            browser_profile=_profile(persistent_context=True)
        )
        engine._acquired = True
        with pytest.raises(TransientException, match="persistent") as exc:
            engine._check_restartable()
        assert exc.value.kind is TransientKind.BROWSER_CRASH

    def test_standard_engine_permits_restart(self) -> None:
        engine, _ = _playwright_engine(browser_profile=_profile())
        engine._acquired = True
        engine._check_restartable()


class TestPerRunUserDataDir:
    async def test_without_a_root_a_scratch_dir_lives_as_long_as_acquire(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine, fake = _playwright_engine(
            browser_profile=_profile(persistent_context=True)
        )
        monkeypatch.setattr(engine, "_session", nullcontext)
        async with engine.acquire():
            assert fake.firefox.persistent is not None
            user_data_dir = Path(fake.firefox.persistent[0])
            assert user_data_dir.is_dir()
        assert not user_data_dir.parent.exists()

    def test_two_engines_without_a_root_never_share_one(self) -> None:
        dirs = [
            CamoufoxEngine(_Scraper())._build_launch_kwargs()["user_data_dir"]
            for _ in range(2)
        ]
        assert dirs[0] != dirs[1]


class TestCamoufoxLaunchKwargs:
    def test_anonymous_run_gets_a_camoufox_user_data_dir(
        self, root: Path
    ) -> None:
        kwargs = CamoufoxEngine(
            _Scraper(), user_data_root=root
        )._build_launch_kwargs()
        assert kwargs["user_data_dir"] == str(root / "camoufox")
        # Created at launch, not while the kwargs are built: a launch that
        # never happens leaves nothing behind.
        assert not root.exists()
        assert kwargs["persistent_context"] is True
        assert "proxy" not in kwargs

    def test_profile_names_the_dir_and_options_override(
        self, root: Path
    ) -> None:
        profile = _profile(
            name="cf",
            camoufox_options={
                "humanize": False,
                "firefox_user_prefs": {"pdfjs.disabled": False, "x.y": 1},
            },
        )
        kwargs = CamoufoxEngine(
            _Scraper(),
            browser_profile=profile,
            proxy=_PROXY,
            user_data_root=root,
        )._build_launch_kwargs()
        assert kwargs["user_data_dir"] == str(root / "cf")
        assert kwargs["humanize"] is False
        assert kwargs["proxy"] == _PROXY_DICT
        prefs = kwargs["firefox_user_prefs"]
        assert prefs["pdfjs.disabled"] is False  # profile wins per-key
        assert prefs["x.y"] == 1
        assert prefs["browser.link.open_newwindow"] == 1  # defaults kept

    def test_every_default_pref_survives_a_profile_with_its_own(
        self, root: Path
    ) -> None:
        profile = _profile(camoufox_options={"firefox_user_prefs": {"x.y": 1}})
        prefs = CamoufoxEngine(
            _Scraper(), browser_profile=profile, user_data_root=root
        )._build_launch_kwargs()["firefox_user_prefs"]
        assert prefs == {**DEFAULT_FIREFOX_USER_PREFS, "x.y": 1}
        assert CamoufoxEngine(
            _Scraper(), user_data_root=root
        )._build_launch_kwargs()["firefox_user_prefs"] == (
            DEFAULT_FIREFOX_USER_PREFS
        )


def _launched(launcher: _Launcher) -> dict[str, Any]:
    """What ``launcher`` was launched with, on either path."""
    if launcher.persistent is not None:
        return launcher.persistent[1]
    assert launcher.launch_kwargs is not None
    return launcher.launch_kwargs


class TestProxySettings:
    """A proxy URL, ``ENVIRONMENT`` (no proxy option) or ``DIRECT``."""

    @pytest.mark.parametrize("persistent", [False, True])
    async def test_direct_chromium_launches_with_no_proxy_server(
        self, root: Path, persistent: bool
    ) -> None:
        engine, fake = _playwright_engine(
            browser_profile=_profile(
                browser_type="chromium",
                persistent_context=persistent,
                launch_options={
                    "args": ["--mute-audio"],
                    "proxy": {"server": "http://profile-proxy:1"},
                },
            ),
            proxy=ProxySetting.DIRECT,
            user_data_root=root,
        )
        await engine._open_context()
        kwargs = _launched(fake.chromium)
        assert kwargs["args"] == ["--mute-audio", "--no-proxy-server"]
        assert "proxy" not in kwargs  # not even the profile's

    @pytest.mark.parametrize("persistent", [False, True])
    async def test_direct_firefox_sets_the_no_proxy_pref(
        self, root: Path, persistent: bool
    ) -> None:
        engine, fake = _playwright_engine(
            browser_profile=_profile(
                persistent_context=persistent,
                launch_options={
                    "firefox_user_prefs": {"x.y": 1, "network.proxy.type": 5}
                },
            ),
            proxy=ProxySetting.DIRECT,
            user_data_root=root,
        )
        await engine._open_context()
        kwargs = _launched(fake.firefox)
        assert kwargs["firefox_user_prefs"] == {
            "x.y": 1,
            "network.proxy.type": 0,
        }
        assert "proxy" not in kwargs
        assert "args" not in kwargs

    async def test_direct_webkit_is_refused(self) -> None:
        engine, _ = _playwright_engine(
            browser_type="webkit", proxy=ProxySetting.DIRECT
        )
        with pytest.raises(ValueError, match="webkit"):
            await engine._open_context()

    async def test_explicit_proxy_beats_a_profile_context_proxy(self) -> None:
        engine, fake = _playwright_engine(
            browser_profile=_profile(
                context_options={"proxy": {"server": "http://profile-proxy:1"}}
            ),
            proxy=_PROXY,
        )
        await engine._open_context()
        assert _launched(fake.firefox)["proxy"] == _PROXY_DICT
        context_kwargs = fake.firefox.browser.context_kwargs
        assert context_kwargs is not None
        # Left out, so the context uses the browser's: the explicit one.
        assert "proxy" not in context_kwargs

    @pytest.mark.parametrize("persistent", [False, True])
    async def test_direct_drops_a_profile_context_proxy(
        self, root: Path, persistent: bool
    ) -> None:
        engine, fake = _playwright_engine(
            browser_profile=_profile(
                persistent_context=persistent,
                context_options={
                    "proxy": {"server": "http://profile-proxy:1"}
                },
            ),
            proxy=ProxySetting.DIRECT,
            user_data_root=root,
        )
        await engine._open_context()
        assert "proxy" not in _launched(fake.firefox)
        if not persistent:
            context_kwargs = fake.firefox.browser.context_kwargs
            assert context_kwargs is not None
            assert "proxy" not in context_kwargs

    async def test_environment_keeps_a_profile_context_proxy(self) -> None:
        profile_proxy = {"server": "http://profile-proxy:1"}
        engine, fake = _playwright_engine(
            browser_profile=_profile(context_options={"proxy": profile_proxy}),
        )
        await engine._open_context()
        context_kwargs = fake.firefox.browser.context_kwargs
        assert context_kwargs is not None
        assert context_kwargs["proxy"] == profile_proxy

    @pytest.mark.parametrize("browser_type", ["chromium", "firefox"])
    async def test_environment_passes_no_proxy_option(
        self, browser_type: str
    ) -> None:
        engine, fake = _playwright_engine(
            browser_type=browser_type, proxy=ProxySetting.ENVIRONMENT
        )
        await engine._open_context()
        assert _launched(getattr(fake, browser_type)) == {"headless": True}

    def test_camoufox_direct_sets_the_no_proxy_pref(self, root: Path) -> None:
        profile = _profile(
            camoufox_options={
                "proxy": {"server": "http://profile-proxy:1"},
                "firefox_user_prefs": {"x.y": 1, "network.proxy.type": 5},
            }
        )
        kwargs = CamoufoxEngine(
            _Scraper(),
            browser_profile=profile,
            proxy=ProxySetting.DIRECT,
            user_data_root=root,
        )._build_launch_kwargs()
        assert "proxy" not in kwargs  # not even the profile's
        assert kwargs["firefox_user_prefs"] == {
            **DEFAULT_FIREFOX_USER_PREFS,
            "x.y": 1,
            "network.proxy.type": 0,
        }

    def test_camoufox_environment_passes_no_proxy_option(
        self, root: Path
    ) -> None:
        kwargs = CamoufoxEngine(
            _Scraper(), proxy=ProxySetting.ENVIRONMENT, user_data_root=root
        )._build_launch_kwargs()
        assert "proxy" not in kwargs
        assert kwargs["firefox_user_prefs"] == DEFAULT_FIREFOX_USER_PREFS
