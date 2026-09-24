"""``PlaywrightTransport._build_engine`` maps a choice to a constructor.

The choice itself is ``ResolvedRequirements.engine_for``, pinned for every
requirement combination in ``test_requirements_table.py``. What is left here
is the transport's own half: ``_ENGINE_BUILDERS`` has an entry for each answer
``engine_for`` can give, and the browser type it returns — including one the
constructor was handed rather than derived — reaches the engine.

Engines are only constructed, never launched — no browser needed.
"""

from __future__ import annotations

from typing import Any, ClassVar

from jkent.data_types import BaseScraper, DriverRequirement
from jkent.driver.browser_engine.engines import (
    BrowserEngine,
    CamoufoxEngine,
    PlaywrightEngine,
)
from jkent.driver.unified_driver.transport.playwright_transport import (
    PlaywrightTransport,
)


def _scraper_with(*reqs: DriverRequirement) -> BaseScraper[dict[str, Any]]:
    class _Scraper(BaseScraper[dict[str, Any]]):
        driver_requirements: ClassVar[list[DriverRequirement]] = list(reqs)

    return _Scraper()


def _built_engine(
    scraper: BaseScraper[dict[str, Any]],
    *,
    browser_type: str | None = None,
) -> BrowserEngine:
    return PlaywrightTransport(
        scraper, browser_type=browser_type
    )._build_engine()


def test_camoufox_choice_builds_a_camoufox_engine() -> None:
    engine = _built_engine(_scraper_with(DriverRequirement.CFCAP_HANDLER))
    assert isinstance(engine, CamoufoxEngine)


def test_playwright_choice_builds_an_engine_on_the_chosen_browser() -> None:
    """The constructor's ``browser_type`` travels through to the engine."""
    engine = _built_engine(
        _scraper_with(DriverRequirement.FF_ALIKE), browser_type="webkit"
    )
    assert isinstance(engine, PlaywrightEngine)
    assert engine._browser_type == "webkit"


def test_build_engine_is_camoufox() -> None:
    """``browser_type="camoufox"`` builds a camoufox engine (no CFCAP needed)."""
    engine = _built_engine(_scraper_with(), browser_type="camoufox")
    assert isinstance(engine, CamoufoxEngine)


def test_default_is_playwright_engine() -> None:
    """Contrast: a plain ``PlaywrightTransport`` builds a playwright engine."""
    engine = _built_engine(_scraper_with())
    assert isinstance(engine, PlaywrightEngine)


def test_should_restart_recognizes_camoufox_crash() -> None:
    """The camoufox engine's predicate flags ``Connection closed``.

    Asked of the built engine: before ``open`` the transport answers with the
    base predicate, which would miss an override on ``CamoufoxEngine``.
    """
    engine = _built_engine(_scraper_with(), browser_type="camoufox")
    assert isinstance(engine, CamoufoxEngine)
    assert engine.should_restart(Exception("Connection closed")) is True
    assert engine.should_restart(ValueError("unrelated")) is False


def test_a_browser_nobody_chose_is_left_to_the_profile() -> None:
    """No explicit or requirement-selected browser: the engine gets ``None``.

    So a profile's ``browser_type`` (then the engine's own default) decides,
    rather than ``engine_for``'s fallback posing as an explicit choice.
    """
    engine = _built_engine(_scraper_with(DriverRequirement.JS_EVAL))
    assert isinstance(engine, PlaywrightEngine)
    assert engine._browser_type is None


def test_a_requirement_selected_browser_is_explicit() -> None:
    engine = _built_engine(_scraper_with(DriverRequirement.FF_ALIKE))
    assert isinstance(engine, PlaywrightEngine)
    assert engine._browser_type == "firefox"


def test_headless_is_unset_unless_given() -> None:
    """An unset transport ``headless`` lets the profile decide."""
    for scraper in (
        _scraper_with(DriverRequirement.JS_EVAL),
        _scraper_with(DriverRequirement.CFCAP_HANDLER),
    ):
        engine = PlaywrightTransport(scraper)._build_engine()
        assert engine._headless is None  # type: ignore[attr-defined]
        engine = PlaywrightTransport(scraper, headless=True)._build_engine()
        assert engine._headless is True  # type: ignore[attr-defined]
