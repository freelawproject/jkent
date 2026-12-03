"""Request queue operations for SQLManager."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Final, NamedTuple

import sqlalchemy as sa
from sqlalchemy import case, exists, func, insert, or_, select, update
from typing_extensions import override

from jkent.driver.database_engine.database import execute_rowcount
from jkent.driver.database_engine.models import Request, RequestStatus
from jkent.driver.database_engine.sql_manager._base import SQLManagerBase
from jkent.driver.database_engine.sql_manager._types import (
    DequeuedRow,
    InsertResult,
    RequestInsert,
    StoredResponse,
    compute_cache_key,
    model_columns,
)
from jkent.driver.database_engine.stored_body import training_sample_clauses
from jkent.driver.database_engine.timestamps import (
    TIMESTAMP_FORMAT,
    epoch_seconds,
    now,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from jkent.driver.database_engine.enums import SpeculationOutcome

logger = logging.getLogger(__name__)

_DEQUEUED_COLUMNS: Final = model_columns(DequeuedRow, Request).values()


class IllegalTransitionError(RuntimeError):
    """A status write found its row missing, or not in the status it leaves."""

    def __init__(
        self,
        request_id: int,
        source: RequestStatus,
        target: RequestStatus,
        actual: RequestStatus | None,
    ) -> None:
        """Describe the refused move.

        Args:
            request_id: The row the write targeted.
            source: The status the write requires.
            target: The status it would have written.
            actual: The row's status, or ``None`` when the row is missing.
        """
        super().__init__(request_id, source, target, actual)
        self.request_id = request_id
        self.source = source
        self.target = target
        self.actual = actual

    @override
    def __str__(self) -> str:
        """The refused move, readable.

        Returns:
            The row, the move, and what the row actually holds.
        """
        found = "missing" if self.actual is None else f"{self.actual}"
        return (
            f"request {self.request_id}: cannot move {self.source} -> "
            f"{self.target}; row is {found}"
        )


def transition_stmt(
    source: RequestStatus,
    target: RequestStatus,
    *where: sa.ColumnElement[bool],
    **values: object,
) -> sa.Update:
    """The guarded UPDATE moving rows from ``source`` to ``target``.

    Every status write goes through here, so each move is checked against
    :meth:`RequestStatus.transitions`. ``source == target`` writes
    ``values`` without a status change, under the same guard.

    Args:
        source: The status a row must be in to match.
        target: The status to write.
        *where: Further row filters (the id, for a single-row move).
        **values: Further columns to write with the move.

    Returns:
        The UPDATE, for the caller to execute.

    Raises:
        ValueError: ``source -> target`` is not an allowed transition.
    """
    if (
        source != target
        and (source, target) not in RequestStatus.transitions()
    ):
        raise ValueError(f"{source} -> {target} is not a request transition")
    return (
        update(Request)
        .where(Request.status == source, *where)
        .values(status=target, **values)
    )


async def transition(
    session: AsyncSession,
    request_id: int,
    source: RequestStatus,
    target: RequestStatus,
    **values: object,
) -> None:
    """Move ``request_id`` from ``source`` to ``target``, writing ``values``.

    The UPDATE matches only while the row is in ``source``, so a row some
    other path already moved is never overwritten. A disallowed
    ``source -> target`` raises ``ValueError`` (see :func:`transition_stmt`).

    Args:
        session: The open write session (no commit).
        request_id: The row to move.
        source: The status the row must be in.
        target: The status to write; one of
            :meth:`RequestStatus.transitions` from ``source``.
        **values: Further columns to write with the move.

    Raises:
        IllegalTransitionError: The row is missing or not in ``source``.
    """
    moved = await execute_rowcount(
        session,
        transition_stmt(source, target, Request.id == request_id, **values),
    )
    if moved != 1:
        actual = await session.scalar(
            select(Request.status).where(Request.id == request_id)
        )
        raise IllegalTransitionError(request_id, source, target, actual)


async def mark_failed(
    session: AsyncSession, request_id: int, error_message: str
) -> None:
    """Move ``request_id`` IN_PROGRESS -> FAILED (no commit).

    Args:
        session: The open write session.
        request_id: The row to mark.
        error_message: What to store as ``last_error``.
    """
    await transition(
        session,
        request_id,
        RequestStatus.IN_PROGRESS,
        RequestStatus.FAILED,
        completed_at=now(),
        last_error=error_message,
    )


def _dequeuable() -> tuple[sa.ColumnElement[bool], ...]:
    """What makes a row claimable: pending, and past any retry backoff.

    Returns:
        The ``WHERE`` terms every dequeue selection shares.
    """
    return (
        Request.status == RequestStatus.PENDING,
        or_(
            Request.started_at.is_(None),
            Request.started_at <= func.datetime("now", "subsec"),
        ),
    )


def _pending_lanes() -> sa.CTE:
    """Every lane code with a pending row, as the one-column CTE ``code``.

    A loose index scan: one seek of ``idx_requests_status_lane_priority``
    for the lowest pending lane, then one for the next lane above each, so
    it costs a seek per lane however deep the backlog. A plain ``SELECT
    DISTINCT`` walks every pending row unless ANALYZE statistics are
    present, and jkent never runs ANALYZE.

    The last row is a NULL ``code`` (no lane above the highest), which
    matches no row.

    Returns:
        The recursive CTE.
    """
    after = Request.__table__.alias()
    lanes = (
        select(func.min(Request.rate_limit).label("code"))
        .where(Request.status == RequestStatus.PENDING)
        .cte("pending_lane", recursive=True)
    )
    following = (
        select(func.min(after.c.rate_limit))
        .where(
            after.c.status == RequestStatus.PENDING,
            after.c.rate_limit > lanes.c.code,
        )
        .correlate(lanes)
        .scalar_subquery()
    )
    return lanes.union_all(select(following).where(lanes.c.code.is_not(None)))


def _next_pending_id_any_lane() -> Select[tuple[int]]:
    """:func:`next_pending_id` over every lane :func:`_pending_lanes` finds.

    Returns:
        The select, built once: it takes no parameters, and building it
        costs more than running it.
    """
    lanes = _pending_lanes()
    candidate = Request.__table__.alias()
    best_in_lane = (
        select(Request.id)
        .where(*_dequeuable(), Request.rate_limit == lanes.c.code)
        .order_by(Request.priority.asc(), Request.id.asc())
        .limit(1)
        .correlate(lanes)
        .scalar_subquery()
    )
    return (
        select(candidate.c.id)
        .select_from(lanes)
        .join(candidate, candidate.c.id == best_in_lane)
        .order_by(candidate.c.priority.asc(), candidate.c.id.asc())
        .limit(1)
    )


_NEXT_PENDING_ID_ANY_LANE: Final = _next_pending_id_any_lane()


def next_pending_id(
    rate_limits: Sequence[int] | None = None,
) -> Select[tuple[int]]:
    """The id of the row the next dequeue claims.

    Pending and past any retry backoff, by priority, then FIFO by id.
    Each lane's best row is found by its own search of
    ``idx_requests_status_lane_priority``, which stores that order, and the
    best of those wins, so a deep backlog in a lane that is not being asked
    for is never walked and the only sort is over one row per lane.

    With *rate_limits*, those are the lanes searched, plus the pre-resolved
    rows of every lane: one is never sent, so no lane holds it back. Their
    best is one search of ``idx_requests_preresolved``. Without, the lanes
    are every lane with a pending row, read off the same index by
    :func:`_pending_lanes` — not the scraper's lane table, so a row whose
    lane the table does not name is still claimed, and fails loudly where
    its lane is decoded, rather than sitting pending forever.

    Args:
        rate_limits: Lane codes to claim from; ``None`` for any lane. An
            empty sequence claims pre-resolved rows only.

    Returns:
        The select yielding that one id, if any row qualifies.
    """
    if rate_limits is None:
        return _NEXT_PENDING_ID_ANY_LANE
    best_per_lane = [
        select(
            select(Request.id, Request.priority)
            .where(*_dequeuable(), Request.rate_limit == code)
            .order_by(Request.priority.asc(), Request.id.asc())
            .limit(1)
            .subquery()
        )
        for code in rate_limits
    ]
    best_preresolved = select(
        select(Request.id, Request.priority)
        .where(*_dequeuable(), Request.preresolved.is_(True))
        .order_by(Request.priority.asc(), Request.id.asc())
        .limit(1)
        .subquery()
    )
    best = sa.union_all(*best_per_lane, best_preresolved).subquery()
    return (
        select(best.c.id)
        .order_by(best.c.priority.asc(), best.c.id.asc())
        .limit(1)
    )


class RetryState(NamedTuple):
    """A request's retry bookkeeping, as :meth:`get_retry_state` reads it."""

    retry_count: int
    cumulative_backoff: float


class RequestQueueMixin(SQLManagerBase):
    """Request table database operations."""

    async def _find_by_dedup_key_in_session(
        self, session: AsyncSession, dedup_key: str
    ) -> int | None:
        """Find a request ID by deduplication key inside an existing session.

        Args:
            session: The open session to query.
            dedup_key: The key to look up.

        Returns:
            The row's id, or ``None`` when no row holds that key.
        """
        result = await session.execute(
            select(Request.id).where(Request.deduplication_key == dedup_key)
        )
        return result.scalar()

    async def insert_request(
        self,
        params: RequestInsert,
        *,
        preresolved_response: StoredResponse | None = None,
    ) -> InsertResult:
        """Insert a new request into the queue (own transaction).

        See :meth:`insert_request_in_session` — this is the same insert
        wrapped in its own write session and commit.

        Args:
            params: The row to insert.
            preresolved_response: A captured response to land with it.

        Returns:
            The row's id and whether it is new.
        """
        async with self._write_session() as session:
            result = await self.insert_request_in_session(
                session, params, preresolved_response=preresolved_response
            )
            await session.commit()
            return result

    async def insert_request_in_session(
        self,
        session: AsyncSession,
        params: RequestInsert,
        *,
        preresolved_response: StoredResponse | None = None,
    ) -> InsertResult:
        """Insert a request inside an existing session (no commit).

        Deduplication is the ``uq_requests_dedup_key`` constraint's job: its
        ``ON CONFLICT IGNORE`` turns a duplicate — against a committed row, an
        earlier row in this same transaction, or a racing writer — into a
        no-op INSERT, which is then resolved to the existing row's id. No
        lookup precedes the INSERT, so the common (new-key) case is one
        statement. The insert runs as a Core INSERT so the ignored case is a
        missing RETURNING row rather than an ORM ``FlushError`` that poisons
        the whole session.

        When ``preresolved_response`` is given, the request is inserted with
        its response columns already populated and ``preresolved=True`` — one
        atomic INSERT, so a promoted incidental (see the driver's
        ``Request.incidental`` handling) lands with its body in the same
        transaction that enqueues it. The worker then skips the transport and
        runs the step against this stored response. A pre-resolved
        insert that deduplicates drops the captured response in favour of the
        existing row, and logs a warning.

        Args:
            session: The open session to insert into.
            params: The row to insert.
            preresolved_response: A captured response to land with it.

        Returns:
            :class:`InsertResult`: the row's id and whether it is new.

        Raises:
            RuntimeError: If the INSERT was ignored but no row holds the
                dedup key it conflicted on.
        """
        values = params.model_dump()
        values.update(
            status=RequestStatus.PENDING,
            cache_key=compute_cache_key(params),
        )
        if preresolved_response is not None:
            values.update(
                preresolved_response.model_dump(),
                preresolved=True,
                response_created_at=now(),
            )

        result = await session.execute(
            insert(Request).values(**values).returning(Request.id)
        )
        inserted_id = result.scalar()
        if inserted_id is not None:
            return InsertResult(inserted_id, True)

        # The DDL-level ON CONFLICT IGNORE swallowed the insert: another
        # writer (or an earlier row in this same transaction) owns this
        # dedup key. Resolve to that row's id.
        existing = (
            await self._find_by_dedup_key_in_session(
                session, params.deduplication_key
            )
            if params.deduplication_key is not None
            else None
        )
        if existing is None:
            raise RuntimeError(
                f"INSERT for {params.url!r} was ignored but no row holds "
                f"dedup key {params.deduplication_key!r}"
            )
        if preresolved_response is not None:
            # Deduplicating an ordinary enqueue is routine; deduplicating a
            # pre-resolved one discards a captured response body.
            logger.warning(
                "Pre-resolved insert for %s deduplicated against request "
                "%d (dedup key %r); the captured response was dropped.",
                params.url,
                existing,
                params.deduplication_key,
            )
        return InsertResult(existing, False)

    async def dequeue_next_request(
        self,
        rate_limits: Sequence[int] | None = None,
    ) -> DequeuedRow | None:
        """Atomically dequeue the next pending request.

        This method atomically selects and marks a request as 'in_progress'
        in a single database operation using UPDATE ... RETURNING. This
        prevents race conditions where multiple workers could select the
        same request.

        The retry-backoff gate compares ``started_at`` against
        ``datetime('now', 'subsec')``: ``schedule_retry`` writes the stamp
        with its fractional part intact, and a whole-second ``'now'`` would
        quantize eligibility to second boundaries — re-synchronizing the
        very retries the sub-second jitter was written to spread out.

        Args:
            rate_limits: Lane codes to claim from (``requests.rate_limit``);
                ``None`` claims from any lane. A pre-resolved row is
                claimed whatever its lane, so an empty sequence claims
                pre-resolved rows only.

        Returns:
            :class:`DequeuedRow`, or None if no row qualifies.
        """
        async with self._write_session() as session:
            stmt = transition_stmt(
                RequestStatus.PENDING,
                RequestStatus.IN_PROGRESS,
                Request.id == next_pending_id(rate_limits).scalar_subquery(),
                started_at=now(),
            ).returning(*_DEQUEUED_COLUMNS)
            result = await session.execute(stmt)
            row = result.first()
            await session.commit()
            return DequeuedRow.model_validate(row) if row else None

    async def mark_request_completed(
        self,
        request_id: int,
        *,
        speculation_outcome: SpeculationOutcome | None = None,
    ) -> None:
        """Mark a request as completed.

        Args:
            request_id: The database ID of the request.
            speculation_outcome: Written to the row when given — the outcome
                of a probe completed without storing a response. ``None``
                leaves the column as it is.
        """
        async with self._write_session() as session:
            await self.mark_request_completed_in_session(
                session, request_id, speculation_outcome=speculation_outcome
            )
            await session.commit()

    async def mark_request_completed_in_session(
        self,
        session: AsyncSession,
        request_id: int,
        *,
        speculation_outcome: SpeculationOutcome | None = None,
    ) -> None:
        """Move a request IN_PROGRESS -> COMPLETED (no commit).

        See :func:`transition` for what raises.

        Args:
            session: The open write session.
            request_id: The database ID of the request.
            speculation_outcome: Written with the move when given;
                ``None`` leaves the column as it is.
        """
        await transition(
            session,
            request_id,
            RequestStatus.IN_PROGRESS,
            RequestStatus.COMPLETED,
            completed_at=now(),
            **(
                {}
                if speculation_outcome is None
                else {"speculation_outcome": speculation_outcome}
            ),
        )

    async def mark_request_failed(
        self, request_id: int, error_message: str
    ) -> None:
        """Move a request IN_PROGRESS -> FAILED.

        See :func:`transition` for what raises.

        Args:
            request_id: The database ID of the request.
            error_message: Error message describing the failure.
        """
        async with self._write_session() as session:
            await mark_failed(session, request_id, error_message)
            await session.commit()

    async def get_retry_state(self, request_id: int) -> RetryState | None:
        """Get retry state for a request.

        Args:
            request_id: The database ID of the request.

        Returns:
            :class:`RetryState`, or None if the request does not exist.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(Request.retry_count, Request.cumulative_backoff).where(
                    Request.id == request_id
                )
            )
            row = result.tuples().first()
            return RetryState(*row) if row else None

    async def schedule_retry(
        self,
        request_id: int,
        new_cumulative_backoff: float,
        delay_seconds: float,
        error: str,
    ) -> None:
        """Schedule a request for retry with backoff.

        The delay is not stored as a number — it is expressed by pushing
        ``started_at`` that far into the future, which is the gate
        ``dequeue_next_request`` actually honours.

        Args:
            request_id: The database ID of the request.
            new_cumulative_backoff: Updated cumulative backoff time.
            delay_seconds: How long the request must wait before it is
                eligible again. Must be finite and non-negative.
            error: Error message from the current attempt.

        Raises:
            ValueError: If *delay_seconds* is NaN, infinite or negative.
                SQLite answers a modifier it cannot parse with NULL rather
                than an error, and a NULL ``started_at`` is not "no
                schedule" — it is the ready-now sentinel both
                ``dequeue_next_request`` and ``seconds_until_next_pending``
                honour. Such a delay would therefore *delete* the backoff
                and re-dispatch the request in a tight loop against a host
                that just signalled distress, silently. Also raised, with
                nothing written, for a finite delay SQLite still renders as
                NULL — one landing past 9999-12-31, or large enough to
                format in exponent notation.
        """
        if not math.isfinite(delay_seconds) or delay_seconds < 0:
            raise ValueError(
                f"retry delay must be finite and non-negative, got "
                f"{delay_seconds!r} for request {request_id}"
            )
        # The whole of the retry schedule: ``dequeue_next_request`` only
        # claims a pending row once ``started_at`` is in the past, so pushing
        # it forward *is* the wait. Written in the millisecond format every
        # other timestamp uses, with the fractional delay intact — the jitter
        # that separates two workers' retries is usually sub-second, and
        # truncating here would throw exactly that away.
        retry_at = sa.func.strftime(
            TIMESTAMP_FORMAT, "now", f"+{delay_seconds} seconds"
        )
        async with self._write_session() as session:
            # Rendered first, so a NULL is refused rather than stored.
            if (await session.execute(select(retry_at))).scalar() is None:
                raise ValueError(
                    f"retry delay {delay_seconds!r} for request {request_id} "
                    "cannot be scheduled: SQLite renders its retry time as "
                    "NULL"
                )
            await transition(
                session,
                request_id,
                RequestStatus.IN_PROGRESS,
                RequestStatus.PENDING,
                retry_count=Request.retry_count + 1,
                cumulative_backoff=new_cumulative_backoff,
                last_error=error,
                started_at=retry_at,
            )
            await session.commit()

    async def count_pending_requests(self) -> int:
        """Count pending requests in the queue.

        Returns:
            How many rows are PENDING.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(func.count())
                .select_from(Request)
                .where(Request.status == RequestStatus.PENDING)
            )
            return result.scalar() or 0

    async def seconds_until_next_pending(self) -> float | None:
        """Seconds until the soonest pending request becomes dequeuable.

        Returns 0.0 when a pending request is ready now (``started_at`` is
        NULL or already past — e.g. a retry whose backoff has elapsed), the
        positive gap until the soonest future-scheduled request when every
        pending request is still in retry backoff, or None when there are no
        pending requests at all. Lets a worker that just dequeued None sleep
        exactly until the next retry is ready instead of retiring and leaving
        it to the slow monitor poll.

        Uses ``datetime('now', 'subsec')`` on both sides for the same reason
        as ``dequeue_next_request``: retry stamps carry milliseconds, and a
        whole-second "now" would quantize both the gate and the reported gap.

        Returns:
            Seconds to wait, or ``None`` when nothing is pending.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(
                    func.min(
                        case(
                            (
                                or_(
                                    Request.started_at.is_(None),
                                    Request.started_at
                                    <= func.datetime("now", "subsec"),
                                ),
                                0.0,
                            ),
                            else_=(
                                epoch_seconds(Request.started_at)
                                - epoch_seconds(func.datetime("now", "subsec"))
                            ),
                        )
                    )
                ).where(Request.status == RequestStatus.PENDING)
            )
            value = result.scalar()
            return None if value is None else float(value)

    async def restamp_request_start(self, request_id: int) -> None:
        """Reset a request's start timestamps to now, after the rate gate.

        ``started_at`` is stamped at dequeue, before the rate-limiter gate, so
        a DB-derived duration would otherwise include time spent waiting for a
        token. Re-stamping just before execution makes the persisted start
        mark the execute region rather than the queue wait.

        The row must be IN_PROGRESS; see :func:`transition` for what raises.
        """
        async with self._write_session() as session:
            await transition(
                session,
                request_id,
                RequestStatus.IN_PROGRESS,
                RequestStatus.IN_PROGRESS,
                started_at=now(),
            )
            await session.commit()

    async def release_request(self, request_id: int) -> None:
        """Move an interrupted request IN_PROGRESS -> PENDING.

        A row some other path already moved (completed, failed or
        rescheduled before the interruption landed) is left as it is.

        Args:
            request_id: The database ID of the request.
        """
        async with self._write_session() as session:
            await session.execute(
                transition_stmt(
                    RequestStatus.IN_PROGRESS,
                    RequestStatus.PENDING,
                    Request.id == request_id,
                )
            )
            await session.commit()

    async def count_active_requests(self) -> int:
        """Count the rows in :meth:`RequestStatus.active` (pending + claimed).

        Returns:
            How many rows the run still owns.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(func.count())
                .select_from(Request)
                .where(Request.status.in_(RequestStatus.active()))
            )
            return result.scalar() or 0

    async def count_all_requests(self) -> int:
        """Count all requests in the database.

        Returns:
            The ``requests`` row count.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(func.count()).select_from(Request)
            )
            return result.scalar() or 0

    async def has_any_requests(self) -> bool:
        """Whether the database holds any request rows at all.

        An ``EXISTS`` probe, so it stops at the first row instead of
        counting the table.

        Returns:
            ``True`` when at least one row exists.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(exists().select_from(Request))
            )
            return bool(result.scalar())

    async def resolved_response_count(self, step: str) -> int:
        """Count a step's dictionary-training samples.

        The rows ``train_compression_dict`` samples from; see
        :func:`~jkent.driver.database_engine.stored_body.training_sample_clauses`.

        Args:
            step: The step to count samples for.

        Returns:
            How many rows the step could train on.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(func.count())
                .select_from(Request)
                .where(*training_sample_clauses(step))
            )
            return result.scalar() or 0
