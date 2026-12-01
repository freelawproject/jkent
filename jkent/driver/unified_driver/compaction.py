"""Per-step response compaction.

:class:`Compactor` trains a zstd dictionary for a step once it has enough
stored bodies and recompresses them; :class:`Compactors` is the run's
registry of them, built at ``open``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from jkent.driver.database_engine.compression import DEFAULT_DICT_SIZE

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from jkent.data_types import BaseScraper
    from jkent.driver.database_engine.sql_manager import SQLManager

logger = logging.getLogger(__name__)


class Compactor:
    """Per-step compaction — counts in memory, trains once at the threshold.

    One Compactor is created for each scraper step that currently has fewer
    than ``threshold`` stored responses and no dictionary. It tracks the
    step's response count in memory (:meth:`record_request`) instead of
    polling the database. On the call that reaches ``threshold`` it **owns**
    the one-shot job — train a zstd dictionary for the step from its stored
    responses and recompress them — then goes inert for the rest of the run.
    """

    THRESHOLD = 1000

    def __init__(
        self,
        step: str,
        db: SQLManager,
        *,
        threshold: int = THRESHOLD,
        count: int = 0,
        sample_limit: int | None = None,
        dict_size: int = DEFAULT_DICT_SIZE,
    ) -> None:
        """Build a compactor for one step.

        Args:
            step: Name of the step this compactor tracks.
            db: The run database holding the step's stored responses.
            threshold: Completed requests before training fires.
            count: Requests already completed, for a resumed run.
            sample_limit: Responses to train on; defaults to ``threshold``.
            dict_size: Target dictionary size in bytes.
        """
        self.step = step
        self.count = count
        self.threshold = threshold
        self._db = db
        self._sample_limit = (
            sample_limit if sample_limit is not None else threshold
        )
        self._dict_size = dict_size
        self._done = False
        self._checking = False

    @classmethod
    async def for_step(cls, step: str, db: SQLManager) -> Compactor | None:
        """The compactor ``step`` needs at run start, or None if it needs none.

        A step that already has a dictionary needs none; any of its bodies
        still off that dictionary — a pass interrupted between chunks, or a
        body stored behind the recompress cursor — are recompressed now. A
        step whose resolved-response count is already at/over
        :attr:`THRESHOLD` is compacted now and needs none after. Any other
        step gets a compactor seeded with its current count.

        A body that cannot be decompressed is skipped by the pass and keeps
        its old dictionary id, so it still reads as off the dictionary at
        the next open: such a step never converges and is reported here
        rather than silently retried forever.

        Compaction is an optimization: a failure here is logged and leaves
        the step uncompacted for this run rather than failing the open.

        Args:
            step: Name of the step to build a compactor for.
            db: The run database.

        Returns:
            The compactor the step needs, or ``None`` if it needs none.
        """
        try:
            existing = await db.get_compression_dict(step)
            if existing is not None:
                remaining = await db.count_off_dictionary(
                    step, existing.dict_id
                )
                if remaining:
                    logger.info(
                        "Resuming compaction of step %r: %d rows off its "
                        "dictionary",
                        step,
                        remaining,
                    )
                    stats = await db.recompress_responses(
                        step, dict_id=existing.dict_id
                    )
                    if stats.skipped_count:
                        logger.error(
                            "Step %r cannot converge: %d of %d rows off its "
                            "dictionary failed to recompress, and every open "
                            "will retry them",
                            step,
                            stats.skipped_count,
                            remaining,
                        )
                return None
            compactor = cls(
                step,
                db,
                threshold=cls.THRESHOLD,
                count=await db.resolved_response_count(step),
            )
            if compactor.count >= compactor.threshold:
                await compactor._train_and_compact()
                return None
        except Exception:
            logger.exception(
                "Compaction of step %r failed at open; left as is", step
            )
            return None
        return compactor

    async def record_request(self) -> bool:
        """Count one completed request; train+recompress once at the threshold.

        The worker calls this once per request of the step that completed
        with a stored response — not for archive requests, and not for
        failures.

        The in-memory count only says when to look: a worker can count a
        request the training set leaves out (an empty body, a request that
        later fails). On reaching ``threshold`` the count is re-read from
        the database's training set, and training runs only if that is at
        the threshold too; otherwise counting resumes from the re-read
        value. A step that has gained a dictionary by then is left alone.

        Returns:
            ``True`` on the single call that trains the dictionary and
            recompresses the step's responses, and ``False`` every other
            time, including that call when the step cannot be trained on.
            Once it has fired it is inert: later calls neither count nor
            act.
        """
        if self._done:
            return False
        self.count += 1
        if self.count < self.threshold or self._checking:
            return False
        # Claim the check before the first await: record_request has no
        # await between the top guard and here, so setting _checking now
        # makes check-and-claim atomic against the event loop. Concurrent
        # workers on the same step that cross the threshold during the
        # check would otherwise each re-train and re-compress (the shared
        # db lock serializes but does not dedupe them). With the flag set
        # first, only the first caller acts; the others still count.
        self._checking = True
        try:
            return await self._check()
        finally:
            self._checking = False

    async def _check(self) -> bool:
        """Re-read the training set; train once it is at the threshold.

        Calls that land during a re-read are carried over on top of it.
        They may already be in it, which only brings the next re-read
        forward; dropping them could leave the run's last crossing unacted
        on. If they bring the count back to the threshold, re-read again.

        Returns:
            Whether a dictionary was trained and the step recompressed.
        """
        while True:
            before = self.count
            try:
                if await self._db.get_compression_dict(self.step) is not None:
                    self._done = True
                    return False
                stored = await self._db.resolved_response_count(self.step)
            except Exception:
                self._done = True
                logger.exception(
                    "Step %r left uncompacted: could not read its state",
                    self.step,
                )
                return False
            self.count = stored + (self.count - before)
            if stored >= self.threshold:
                self._done = True
                return await self._train_and_compact()
            if self.count < self.threshold:
                return False

    @property
    def done(self) -> bool:
        """Whether the train+recompress has already happened."""
        return self._done

    async def _train_and_compact(self) -> bool:
        """Train a dictionary for the step and recompress its responses.

        The caller has checked the step has no dictionary yet. A step zstd
        cannot train on (no stored bodies, or a corpus too small or
        uniform) is logged and left uncompressed, as is a step whose
        training or recompression fails any other way: compaction is an
        optimization, and its failure must reach neither the worker nor the
        run's open. The next open tries again.

        Returns:
            Whether a dictionary was trained and the step recompressed.
        """
        try:
            dict_id = await self._db.train_compression_dict(
                self.step,
                sample_limit=self._sample_limit,
                dict_size=self._dict_size,
            )
            await self._db.recompress_responses(self.step, dict_id=dict_id)
        except ValueError as exc:
            logger.warning(
                "Step %r left uncompacted: %s", self.step, exc, exc_info=True
            )
            return False
        except Exception:
            logger.exception("Compaction of step %r failed", self.step)
            return False
        return True


class Compactors:
    """The run's per-step compactor registry.

    Built once at ``open`` from the scraper's steps (:meth:`for_scraper`);
    the worker reports each completed request to :meth:`record`, which is a
    no-op for a step that needs no compaction. An empty registry is the null
    object a worker gets when constructed without a run.
    """

    def __init__(self, by_step: Mapping[str, Compactor] | None = None) -> None:
        """Build the registry.

        Args:
            by_step: Compactors by step name; ``None`` is the empty
                registry a worker gets when constructed without a run.
        """
        self._by_step: dict[str, Compactor] = dict(by_step or {})

    @classmethod
    async def for_scraper(
        cls, scraper: BaseScraper[Any], db: SQLManager
    ) -> Compactors:
        """One :meth:`Compactor.for_step` per scraper step that needs one.

        Args:
            scraper: The scraper whose steps are registered.
            db: The run database.

        Returns:
            The run's compactor registry.
        """
        by_step: dict[str, Compactor] = {}
        for step_info in scraper.list_steps():
            compactor = await Compactor.for_step(step_info.name, db)
            if compactor is not None:
                by_step[step_info.name] = compactor
        return cls(by_step)

    def for_step(self, step: str) -> Compactor | None:
        """Look up a step's compactor.

        Args:
            step: Name of the step.

        Returns:
            The compactor tracking ``step``, or ``None`` if it needs no
            compaction.
        """
        return self._by_step.get(step)

    async def record(self, step: str) -> None:
        """Count one completed request toward ``step``'s compactor, if any."""
        compactor = self._by_step.get(step)
        if compactor is not None:
            await compactor.record_request()

    def __iter__(self) -> Iterator[str]:
        """Iterate the registry.

        Returns:
            An iterator over the step names that have a compactor.
        """
        return iter(self._by_step)

    def __len__(self) -> int:
        """Size the registry.

        Returns:
            How many steps have a compactor.
        """
        return len(self._by_step)
