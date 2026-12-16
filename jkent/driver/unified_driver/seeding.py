"""Getting work into a run: entry seeding and speculation templates.

:class:`Seeder` enqueues a fresh run's entry requests and sets up its
speculation templates. A run database is pinned to the seed set it was
created with; nothing adds entries to a populated one. It is a policy
object over a queue and a database; the run creates one at ``open`` and
delegates to it.

A fresh run seeds in two halves. :meth:`Seeder.plan` builds and checks
everything the seed will write, writing nothing; :meth:`Seeder.seed`
writes it, speculation tracking and entry requests in one transaction.
Request rows are what tell a later open that the run was seeded, so they
exist only once speculation was set up too: a failure in between leaves an
empty database, and the next open seeds it as a first one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from jkent.driver._speculation_support import get_entry_requests
from jkent.driver.unified_driver.speculation import SpeculationManager

if TYPE_CHECKING:
    from jkent.data_types import BaseScraper
    from jkent.driver.database_engine.sql_manager import (
        RequestInsert,
        SeedParams,
        SQLManager,
    )
    from jkent.driver.unified_driver.persistence import RequestQueue

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeedPlan:
    """A fresh run's seed, built and checked but not yet written.

    Attributes:
        entries: The entry request rows, in seed order.
        speculation: The manager over the templates the seed discovered.
    """

    entries: list[RequestInsert]
    speculation: SpeculationManager


class Seeder:
    """Seeds entry requests and discovers speculation templates."""

    def __init__(
        self,
        scraper: BaseScraper[Any],
        queue: RequestQueue,
        db: SQLManager,
    ) -> None:
        """Bind the seeder to one run's scraper, queue, and database.

        Args:
            scraper: The scraper whose entries and templates are seeded.
            queue: The request queue the entry requests are inserted into.
            db: The run database, used to persist speculation state.
        """
        self.scraper = scraper
        self._queue = queue
        self._db = db

    async def plan(self, seed_params: SeedParams | None) -> SeedPlan:
        """Build and check a fresh queue's seed, writing nothing.

        ``seed_params`` invocations go through ``initial_seed()``; without
        them every no-arg ``@entry`` is invoked (a scraper with none raises
        ``ScraperConfigError``). Speculative entries yield no requests
        here — they store templates on the scraper, which the plan's
        manager discovers (refusing two seeded from one cursor key).

        Args:
            seed_params: The run's seed parameters, or ``None`` for the
                scraper's no-arg entries.

        Returns:
            The plan for :meth:`seed` to write.
        """
        entries = [
            await self._queue.root_request_row(entry_request)
            for entry_request in get_entry_requests(self.scraper, seed_params)
        ]
        manager = SpeculationManager(
            self.scraper, self._queue, self._db, seed_params=seed_params
        )
        manager.discover()
        return SeedPlan(entries=entries, speculation=manager)

    async def seed(self, plan: SeedPlan) -> SpeculationManager | None:
        """Write *plan*: speculation, then entry requests, in one transaction.

        Args:
            plan: What :meth:`plan` built.

        Returns:
            The seeded manager, or ``None`` when the scraper has no
            speculation at all — the fact the worker needs, see
            :mod:`~jkent.driver.unified_driver.wiring`.
        """
        manager = plan.speculation
        await manager.load()
        async with self._db._write_session() as session:
            if manager.has_state:
                await manager.seed_in(session)
            for entry in plan.entries:
                await self._db.insert_request_in_session(session, entry)
            await session.commit()
        return manager if manager.has_state else None

    async def setup_speculation(
        self, seed_params: SeedParams | None
    ) -> SpeculationManager | None:
        """Resume speculation: load persisted state, seed probes.

        On resume ``initial_seed`` never ran, so there are no templates to
        discover; :meth:`SpeculationManager.load` reconstructs them from
        persisted ``template_json``.

        Args:
            seed_params: The run's seed parameters, or ``None``.

        Returns:
            The seeded manager, or ``None`` when the scraper has no
            speculation at all — the fact the worker needs, see
            :mod:`~jkent.driver.unified_driver.wiring`.
        """
        manager = SpeculationManager(
            self.scraper, self._queue, self._db, seed_params=seed_params
        )
        manager.discover()
        await manager.load()
        if not manager.has_state:
            return None
        await manager.seed()
        return manager
