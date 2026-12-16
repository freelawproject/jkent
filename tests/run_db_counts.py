"""Raw-SQL reads of a run database after its run has closed it.

The end-to-end tests check what a finished run left on disk, so they open
the file itself rather than going through a live ``SQLManager`` (which is
what ``tests/db_queries.py`` reads through). The counts live here once, so
a schema change is fixed in one place rather than in each test module.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import TYPE_CHECKING

from jkent.driver.database_engine.enums import RequestStatus

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextlib.contextmanager
def run_db(db_path: Path) -> Iterator[sqlite3.Connection]:
    """A plain connection to the run db at *db_path*, closed on exit."""
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        yield conn


def run_counts(db_path: Path) -> dict[str, int]:
    """Row counts a finished run left behind.

    Returns:
        ``completed`` / ``pending`` requests by status, ``with_response``
        requests that stored a response, and the ``results`` and ``errors``
        row counts.
    """
    with run_db(db_path) as conn:

        def count(sql: str, *params: object) -> int:
            return conn.execute(sql, params).fetchone()[0]

        return {
            "completed": count(
                "SELECT COUNT(*) FROM requests WHERE status = ?",
                RequestStatus.COMPLETED.code,
            ),
            "pending": count(
                "SELECT COUNT(*) FROM requests WHERE status = ?",
                RequestStatus.PENDING.code,
            ),
            "with_response": count(
                "SELECT COUNT(*) FROM requests "
                "WHERE response_status_code IS NOT NULL"
            ),
            "results": count("SELECT COUNT(*) FROM results"),
            "errors": count("SELECT COUNT(*) FROM errors"),
        }
