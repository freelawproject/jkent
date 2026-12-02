"""``--camoufox``: run the tests that launch a real camoufox.

Camoufox bundles its own Firefox, a ~200MB fetch, so the tests that launch
it (``@pytest.mark.camoufox``) are opt-in. Without the flag they are skipped
at collection and nothing here imports camoufox. With it they run, and a
launch failure fails them like any other failure: nothing turns it into a
skip. The browser is fetched first if it is missing or outdated, once, in
the controller before any xdist worker starts.
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--camoufox",
        action="store_true",
        help="run the camoufox-marked tests, fetching camoufox's browser "
        "first if it is missing",
    )


def fetch_camoufox() -> None:
    """Install camoufox's browser unless an up-to-date one is present."""
    # Deferred: a run without the flag never imports camoufox.
    from camoufox.pkgman import camoufox_path  # noqa: PLC0415

    camoufox_path(download_if_missing=True)


def pytest_configure(config: pytest.Config) -> None:
    # An xdist worker has ``workerinput``; its controller already fetched.
    if config.getoption("camoufox") and not hasattr(config, "workerinput"):
        fetch_camoufox()


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("camoufox"):
        return
    skip = pytest.mark.skip(reason="needs --camoufox")
    for item in items:
        if item.get_closest_marker("camoufox") is not None:
            item.add_marker(skip)
