#!/usr/bin/env python
"""Run a scraper through the **unified driver** (`ScrapeRun`).

A local-development script: it lives in the jkent repo and is not part of
the installed package (the wheel carries only ``jkent``), so run it from a
checkout. It needs nothing but `jkent[operational]` and an importable scraper
module.

    uv run python scripts/run_unified.py \
        --db runs/foo.db --storage runs/foo-files \
        --params '[{"enumerate_dockets": {...}}]' \
        juriscraper.state.new_york.nycourts_gov.scraper:Site

All the wiring (transport auto-selection from ``driver_requirements``,
browser-profile resolution from ``$JKENT_HOME/profiles``, archive handler)
lives in
:class:`jkent.driver.unified_driver.RunBootstrapper`, and STRICTLY_SERIAL
capping in :meth:`RunConfig.for_scraper`; this script is argv parsing +
progress printing around them. Ctrl-C triggers a graceful, resumable
shutdown. Re-running against the same ``--db`` resumes it. A run database
is pinned to its seed set: ``--params`` is rejected once the database has
requests, so to run different params, use a new ``--db``.

Exit status: 0 when the run completed, 130 when it was interrupted (SIGINT or
SIGTERM, which stop it gracefully and resumably, or Ctrl-C during startup),
and 1 when it raised.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from pydantic import TypeAdapter, ValidationError

from jkent.driver.database_engine.enums import RunStatus
from jkent.driver.database_engine.sql_manager import SeedParams
from jkent.driver.unified_driver import RunBootstrapper, RunConfig, RunHooks

if TYPE_CHECKING:
    from jkent.common.scraper import BaseScraper

# The shell's code for a SIGINT kill; also used for a graceful SIGTERM stop,
# since both leave a resumable run a supervisor must not read as success.
EXIT_INTERRUPTED = 130


def _import_scraper(path: str) -> type[BaseScraper[Any]]:
    """Import a ``module.path:ClassName`` scraper class.

    Args:
        path: A ``module.path:ClassName`` reference to the scraper class.

    Returns:
        The imported scraper class.

    Raises:
        SystemExit: If ``path`` is not of the form ``module:Class``.
    """
    if ":" not in path:
        raise SystemExit(f"bad scraper path {path!r}; want 'module:Class'")
    module_path, class_name = path.rsplit(":", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


# The stored shape itself, so a bad set is refused before it reaches the
# run database the run is then pinned to.
_SEED_PARAMS = TypeAdapter(SeedParams)


def _parse_params(raw: str | None, flag: str) -> SeedParams | None:
    if raw is None:
        return None
    try:
        return _SEED_PARAMS.validate_json(raw)
    except ValidationError as exc:
        raise SystemExit(
            f"{flag} must be a JSON list of {{entry: {{arg: value}}}}: {exc}"
        )


async def _run(args: argparse.Namespace, final: dict[str, str]) -> int:
    """Run the scraper.

    Args:
        args: The parsed command line.
        final: Receives the run's final ``status`` as soon as it is known,
            so an interrupt during teardown can still report it.

    Returns:
        The process exit code.
    """
    scraper_cls = _import_scraper(args.scraper)
    scraper = scraper_cls()
    print(f"Scraper:   {args.scraper}")

    db_path = Path(args.db)
    storage_dir = Path(args.storage)
    print(f"Database:  {db_path}")
    print(f"Storage:   {storage_dir}")

    seed_params = _parse_params(args.params, "--params")

    seen = {"data": 0}

    async def on_data(_data: Any) -> None:
        seen["data"] += 1
        if seen["data"] % 50 == 0:
            print(f"  … {seen['data']} records so far")

    async def on_run_complete(
        name: str, status: str, error: Exception | None
    ) -> None:
        final["status"] = status
        print(
            f"Run complete: {name} → {status}"
            + (f" ({error})" if error else "")
        )

    bootstrapper = RunBootstrapper(
        scraper,
        db_path,
        config=RunConfig(
            seed_params=seed_params,
            num_workers=args.workers,
            worker_ramp_interval=args.worker_ramp,
        ),
        hooks=RunHooks(
            on_data=on_data,
            on_run_complete=on_run_complete,
        ),
        storage_dir=storage_dir,
        # Unset defers to the bootstrapper: headless, except for a scraper
        # that needs a window (CFCAP_HANDLER), which runs headed.
        headless=None if args.headed is None else not args.headed,
        proxy=args.proxy,
    )
    async with bootstrapper as run:
        await run.run()
        print(f"Status: {await run.status()} — {seen['data']} records emitted")
    return _exit_code(final.get("status"))


def _exit_code(status: str | None) -> int:
    if status == RunStatus.COMPLETED.value:
        return 0
    if status == RunStatus.INTERRUPTED.value:
        return EXIT_INTERRUPTED
    return 1


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "scraper",
        help="Scraper coordinates as 'module.path:ClassName'.",
    )
    p.add_argument(
        "--db",
        required=True,
        help="Run database path (created if missing; re-running resumes).",
    )
    p.add_argument(
        "--storage",
        required=True,
        help="Archive download directory.",
    )
    p.add_argument(
        "--params",
        default=None,
        help="JSON list of seed invocations for initial_seed() "
        "(rejected once the database has requests).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker count, pinned for the whole run. Keep at 1 against "
        "Cloudflare-protected sites.",
    )
    p.add_argument(
        "--worker-ramp",
        type=float,
        default=0.0,
        dest="worker_ramp",
        help="Seconds between worker spawns at startup (0 = all at once). "
        "Staggers arrival so --workers browser pages don't launch "
        "simultaneously; the final pool size is unchanged.",
    )
    p.add_argument("--proxy", default=None)
    p.add_argument(
        "--headed",
        action=argparse.BooleanOptionalAction,
        # The docker image exports JKENT_HEADED=1: it exists for the headed
        # Cloudflare OS-click path, so headed is its default. Otherwise unset,
        # leaving it to the scraper: CFCAP_HANDLER runs headed, others not.
        default=True if os.environ.get("JKENT_HEADED") == "1" else None,
        help="Run the browser headed (browser transports only). Defaults "
        "to headed when JKENT_HEADED=1, as in the docker image, and for a "
        "CFCAP_HANDLER scraper, which refuses --no-headed.",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> NoReturn:
    """Parse the command line, run the scraper, and exit with its status."""
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Once the run is open, SIGINT is routed to ``run.stop()`` by the
    # bootstrapper and ``run()`` returns normally, with the exit code taken
    # from the final status; this only catches an interrupt outside that
    # window: during startup (imports, transport/browser launch), or during
    # teardown, once the final status is already known.
    final: dict[str, str] = {}
    try:
        code = asyncio.run(_run(args, final))
    except KeyboardInterrupt:
        status = final.get("status")
        if status is None:
            print("\nInterrupted during startup.")
            code = EXIT_INTERRUPTED
        else:
            print(f"\nInterrupted during shutdown; the run ended {status}.")
            code = _exit_code(status)
    sys.exit(code)


if __name__ == "__main__":
    main()
