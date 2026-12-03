"""``scripts/run_unified.py`` — argv reaches ``RunBootstrapper`` unaltered."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from jkent.driver.database_engine.enums import RunStatus

_SCRIPT = Path(__file__).parents[2] / "scripts" / "run_unified.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_unified", _SCRIPT)
    assert spec is not None
    loader = spec.loader
    assert loader is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class _Scraper:
    pass


def _import_fake_scraper(_path: str) -> type:
    return _Scraper


async def test_params_reach_bootstrapper_when_db_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A launch failure leaves a schema'd, request-less database; the retry
    # with the same --params must seed them, not every no-arg entry. The
    # bootstrapper owns the existing-run guard.
    script = _load_script()
    captured: dict[str, Any] = {}

    class _Bootstrapper:
        def __init__(self, scraper: Any, db_path: Path, **kwargs: Any) -> None:
            captured.update(kwargs)
            raise SystemExit(0)

    monkeypatch.setattr(script, "RunBootstrapper", _Bootstrapper)
    monkeypatch.setattr(script, "_import_scraper", _import_fake_scraper)
    db_path = tmp_path / "run.db"
    db_path.touch()
    params = [{"fetch_page": {"page_id": 1}}]
    args = argparse.Namespace(
        scraper="x:Y",
        db=str(db_path),
        storage=str(tmp_path / "files"),
        params=json.dumps(params),
        workers=1,
        worker_ramp=0.0,
        headed=False,
        proxy=None,
    )

    with pytest.raises(SystemExit):
        await script._run(args, {})

    assert captured["config"].seed_params == params


def _fake_run_bootstrapper(final_status: Any) -> type:
    class _Run:
        def __init__(self, hooks: Any) -> None:
            self._hooks = hooks

        async def run(self) -> None:
            await self._hooks.on_run_complete("Y", final_status, None)

        async def status(self) -> str:
            return "in_progress"

    class _Bootstrapper:
        def __init__(self, scraper: Any, db_path: Path, **kwargs: Any) -> None:
            self._run = _Run(kwargs["hooks"])

        async def __aenter__(self) -> _Run:
            return self._run

        async def __aexit__(self, *_exc: object) -> None:
            return None

    return _Bootstrapper


def _args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        scraper="x:Y",
        db=str(tmp_path / "run.db"),
        storage=str(tmp_path / "files"),
        params=None,
        workers=1,
        worker_ramp=0.0,
        headed=False,
        proxy=None,
        verbose=False,
    )


@pytest.mark.parametrize(
    ("final_status", "code"),
    [
        (RunStatus.COMPLETED, 0),
        # SIGINT/SIGTERM stop the run gracefully and run() returns normally;
        # a supervisor (docker stop, CI) must not read that as success.
        (RunStatus.INTERRUPTED, 130),
    ],
)
def test_exit_code_reflects_final_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    final_status: RunStatus,
    code: int,
) -> None:
    script = _load_script()
    monkeypatch.setattr(
        script, "RunBootstrapper", _fake_run_bootstrapper(final_status)
    )
    monkeypatch.setattr(script, "_import_scraper", _import_fake_scraper)
    monkeypatch.setattr(script, "_parse_args", lambda: _args(tmp_path))

    with pytest.raises(SystemExit) as exc_info:
        script.main()

    assert exc_info.value.code == code


def test_interrupt_during_startup_exits_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _load_script()

    def _interrupt(_path: str) -> type:
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "_import_scraper", _interrupt)
    monkeypatch.setattr(script, "_parse_args", lambda: _args(tmp_path))

    with pytest.raises(SystemExit) as exc_info:
        script.main()

    assert exc_info.value.code == 130


@pytest.mark.parametrize(
    ("env", "argv", "headed"),
    [
        # Unset: the bootstrapper decides (headed only for CFCAP_HANDLER).
        (None, [], None),
        (None, ["--no-headed"], False),
        # The Xvfb image exports JKENT_HEADED=1: headed is its default, since
        # the Cloudflare OS-click path needs a mapped window.
        ("1", [], True),
        ("1", ["--no-headed"], False),
        (None, ["--headed"], True),
    ],
)
def test_headed_defaults_from_jkent_headed(
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    argv: list[str],
    headed: bool | None,
) -> None:
    script = _load_script()
    if env is None:
        monkeypatch.delenv("JKENT_HEADED", raising=False)
    else:
        monkeypatch.setenv("JKENT_HEADED", env)
    monkeypatch.setattr(
        "sys.argv",
        ["run_unified.py", "x:Y", "--db", "d", "--storage", "s", *argv],
    )

    assert script._parse_args().headed is headed


@pytest.mark.parametrize(
    ("headed", "headless"), [(None, None), (True, False), (False, True)]
)
async def test_headed_reaches_bootstrapper_as_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headed: bool | None,
    headless: bool | None,
) -> None:
    # Unset stays unset, so a CFCAP_HANDLER scraper gets its headed default
    # rather than an explicit headless it would refuse.
    script = _load_script()
    captured: dict[str, Any] = {}

    class _Bootstrapper:
        def __init__(self, scraper: Any, db_path: Path, **kwargs: Any) -> None:
            captured.update(kwargs)
            raise SystemExit(0)

    monkeypatch.setattr(script, "RunBootstrapper", _Bootstrapper)
    monkeypatch.setattr(script, "_import_scraper", _import_fake_scraper)
    args = _args(tmp_path)
    args.headed = headed

    with pytest.raises(SystemExit):
        await script._run(args, {})

    assert captured["headless"] is headless


def test_interrupt_after_the_run_finished_reports_its_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ctrl-C during teardown, after the run already reported COMPLETED: the
    # exit code is the run's, not the startup-interrupt 130.
    script = _load_script()

    async def _interrupt(*_args: object) -> None:
        raise KeyboardInterrupt

    bootstrapper = _fake_run_bootstrapper(RunStatus.COMPLETED)
    monkeypatch.setattr(bootstrapper, "__aexit__", _interrupt)
    monkeypatch.setattr(script, "RunBootstrapper", bootstrapper)
    monkeypatch.setattr(script, "_import_scraper", _import_fake_scraper)
    monkeypatch.setattr(script, "_parse_args", lambda: _args(tmp_path))

    with pytest.raises(SystemExit) as exc_info:
        script.main()

    assert exc_info.value.code == 0


@pytest.mark.parametrize(
    "raw",
    [
        # A bare entry name, not an invocation: fails only once seeding runs.
        '["fetch_page"]',
        '[{"fetch_page": {}}, 1]',
        # An entry whose arguments are not an object.
        '[{"fetch_page": 1}]',
        # Not "no params": that would silently seed every no-arg entry.
        "",
        "{}",
        "not json",
    ],
)
def test_malformed_params_are_rejected(raw: str) -> None:
    script = _load_script()

    with pytest.raises(SystemExit, match="--params"):
        script._parse_params(raw, "--params")


def test_params_parse_to_invocations() -> None:
    script = _load_script()
    params = [{"fetch_page": {"page_id": 1}}]

    assert script._parse_params(json.dumps(params), "--params") == params
    assert script._parse_params(None, "--params") is None
