"""The one proxy rule every transport applies: :func:`resolve_proxy`."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jkent.common.scraper import resolve_proxy
from jkent.data_types import BaseScraper, ProxySetting

_RUN = "http://run-proxy:3128"
_SCRAPER = "http://scraper-proxy:3128"


class _ProxiedScraper(BaseScraper[Any]):
    proxy: ClassVar[str | ProxySetting | None] = _SCRAPER


class _DirectScraper(BaseScraper[Any]):
    proxy: ClassVar[str | ProxySetting | None] = ProxySetting.DIRECT


@pytest.mark.parametrize(
    ("scraper", "proxy", "expected"),
    [
        (BaseScraper, None, ProxySetting.ENVIRONMENT),
        (_ProxiedScraper, None, _SCRAPER),
        (_DirectScraper, None, ProxySetting.DIRECT),
        (_ProxiedScraper, _RUN, _RUN),
        (_ProxiedScraper, ProxySetting.DIRECT, ProxySetting.DIRECT),
        (_ProxiedScraper, ProxySetting.ENVIRONMENT, ProxySetting.ENVIRONMENT),
        (_DirectScraper, _RUN, _RUN),
    ],
    ids=[
        "environment by default",
        "scraper: proxy url",
        "scraper: direct",
        "run url over scraper url",
        "run direct over scraper url",
        "run environment over scraper url",
        "run url over scraper direct",
    ],
)
def test_the_run_wins_then_the_scraper_then_the_environment(
    scraper: type[BaseScraper[Any]],
    proxy: str | ProxySetting | None,
    expected: str | ProxySetting,
) -> None:
    assert resolve_proxy(proxy, scraper) == expected
    assert resolve_proxy(proxy, scraper()) == expected
