"""The ``--camoufox`` flag: camoufox-marked tests are opt-in, never skipped.

Each case runs a throwaway suite through the plugin with the browser fetch
stubbed, so no run here downloads anything.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from tests import camoufox_flag

_MARKED = """
import pytest

@pytest.mark.camoufox
def test_launches():
    assert {outcome}
"""


@pytest.fixture
def fetches(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Stub the browser fetch; one entry per call."""
    calls: list[None] = []
    monkeypatch.setattr(
        camoufox_flag, "fetch_camoufox", lambda: calls.append(None)
    )
    return calls


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    # pytest-asyncio is off: unconfigured, it warns into the outer run.
    return pytester.runpytest(
        "-p", "tests.camoufox_flag", "-p", "no:asyncio", "-rs", *args
    )


def test_without_the_flag_a_marked_test_is_skipped(
    pytester: pytest.Pytester, fetches: list[None]
) -> None:
    pytester.makepyfile(_MARKED.format(outcome=True))
    result = _run(pytester)
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["*needs --camoufox*"])
    assert fetches == []


def test_with_the_flag_a_marked_test_runs(
    pytester: pytest.Pytester, fetches: list[None]
) -> None:
    pytester.makepyfile(_MARKED.format(outcome=True))
    _run(pytester, "--camoufox").assert_outcomes(passed=1)
    assert fetches == [None]


def test_with_the_flag_a_failing_marked_test_fails(
    pytester: pytest.Pytester, fetches: list[None]
) -> None:
    """A launch failure is a failure: nothing turns it into a skip."""
    pytester.makepyfile(_MARKED.format(outcome=False))
    _run(pytester, "--camoufox").assert_outcomes(failed=1)


def test_an_unmarked_test_runs_without_the_flag(
    pytester: pytest.Pytester, fetches: list[None]
) -> None:
    pytester.makepyfile("def test_plain():\n    assert True\n")
    _run(pytester).assert_outcomes(passed=1)
    assert fetches == []


def test_an_xdist_worker_does_not_fetch(fetches: list[None]) -> None:
    """Only the controller fetches, before any worker starts."""

    def flag_given(_name: str) -> bool:
        return True

    worker = SimpleNamespace(workerinput={}, getoption=flag_given)
    camoufox_flag.pytest_configure(cast("pytest.Config", worker))
    assert fetches == []
