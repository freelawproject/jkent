"""Concrete worker: the per-worker execution loop for a unified-driver run.

It takes its collaborators as one
:class:`~jkent.driver.unified_driver.wiring.RunCollaborators`: it leases a
handle from the ``Transport``, claims rows from the ``RequestQueue`` for the
rate-limit lanes that can send now, gates on the ``CircuitBreaker`` and the
lane's ``RateLimiter``, resolves via the transport, and hands the response
to the ``StepExecutor``. Retries/skips/marks go
through ``ResponseStorage``; failures are reported to the ``ErrorSink``; step
completions to the ``Compactors`` registry.

Transport recovery is opaque here: a dead resource
arrives as a ``TransientException`` and is retried like any other; the rebuild
happens inside the next ``transport.acquire``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, ClassVar, Protocol

from sqlalchemy.exc import OperationalError

from jkent import observability as obs
from jkent.common.decorator_metadata import get_step_metadata
from jkent.common.exceptions import (
    HTTPResponseAssumptionException,
    PersistentException,
    PersistentHTTPResponseException,
    RequestFailedHalt,
    SpeculationHTTPFailure,
    TransientException,
)
from jkent.data_types import (
    ArchiveResponse,
    DriverRequirement,
    HTTPCodeType,
    Response,
)
from jkent.driver.database_engine.enums import SpeculationOutcome
from jkent.driver.unified_driver.pool import sleep_unless_stopped
from jkent.driver.unified_driver.rate_limiter import RateLimiter
from jkent.driver.unified_driver.transport import QueuedRequest

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from jkent.data_types import ArchiveDecision, Request
    from jkent.driver.database_engine.queue import Dequeued
    from jkent.driver.handles import WorkerHandle
    from jkent.driver.unified_driver.rate_limiter import Turn
    from jkent.driver.unified_driver.steps import AutowaitPage
    from jkent.driver.unified_driver.transport import (
        ArchiveStream,
        AwaitCondition,
    )
    from jkent.driver.unified_driver.wiring import RunCollaborators

logger = logging.getLogger(__name__)

#: Outcomes of a probe that found nothing: stored, completed, no step.
_MISSES = frozenset({SpeculationOutcome.MISS, SpeculationOutcome.STOPPED})


class _TrackOutcome(Protocol):
    """``SpeculationManager.track_outcome``, as the worker calls it."""

    def __call__(
        self, request: Request, response: Response, *, rejected: bool = False
    ) -> Awaitable[SpeculationOutcome | None]: ...


class PoolWorker:
    """A single unit of execution within a run.

    Leases a per-worker handle from the transport, then loops: claim the most
    urgent request whose rate-limit lane can send now (gate, then claim — a
    lane that is not ready holds no worker), resolve it via the transport,
    persist the result,
    and route failures by the exception taxonomy (transient → retry,
    persistent → fail, halt/skip → propagate). Exits on the stop event or a
    drained queue — nothing pending and nothing in flight anywhere in the
    pool — releasing its handle on the way out. The pool is pinned at spawn
    time and never re-grown, so retirement is deliberately conservative.

    A worker observes transport failure at point of use — it is the one
    holding the handle when the resource dies — and recovers by asking the
    transport to restart, then renewing its lease (see
    ``PlaywrightTransport.restart``).

    **Extension points.** Subclasses replacing the request lifecycle (jent's
    replay worker overrides :meth:`_handle_one` to route every miss/error
    through a replay miss policy) build on these members. They carry no
    stability promise here; a subclass pins the ones it uses on its side
    (jent: ``tests/replay/test_poolworker_seam.py``):

    * hooks: ``_handle_one``, ``_execute_preresolved``
    * helpers: ``_step_name``, ``_await_conditions``,
      ``_record_for_compactor``, ``_store_error_for``, ``_fail_request``,
      ``_report_outcome``, ``_request_url``
    * collaborators: ``_transport``, ``_storage``, ``_executor`` (and
      ``StepExecutor.complete_request``), ``_track_speculation``,
      ``_circuit_breaker``, plus ``worker_id`` — each an alias of the
      matching :class:`RunCollaborators` field, also reachable as
      ``self.collaborators``
    """

    # The longest an idle worker sleeps before re-checking the queue. Work
    # can turn up during any idle wait without the worker being told — a
    # sibling's step enqueues children, a retry's backoff ends, a row lands
    # in a ready lane while another lane is waited on — so no wait outlasts
    # this. Local SQLite reads make this poll effectively free.
    IN_FLIGHT_POLL_INTERVAL_S = 0.5

    # Backoff ladder for a dequeue that hits a SQLite lock error. SQLite's own
    # busy_timeout has already elapsed by the time one surfaces, so these
    # delays are about riding out a burst of contention, not waiting on a
    # single lock. Exhausting the ladder re-raises.
    DEQUEUE_RETRY_DELAYS_S: ClassVar[tuple[float, ...]] = (0.1, 0.5, 2.0, 5.0)

    # Only re-stamp started_at when the lease and the breaker/rate gates
    # actually held the request at least this long. The restamp exists so
    # DB-derived durations exclude those waits; when they return immediately
    # (a live handle, tokens available, the none lane, replay — the common
    # case) the dequeue stamp is already honest and the restamp would be a
    # pure extra write transaction per request.
    RESTAMP_MIN_GATE_WAIT_S = 0.01

    # Outcomes that count as server distress. Everything else is either
    # availability evidence (see ``_server_answered``) or no evidence at all.
    #
    # The breaker measures *server availability*, not our success, and that is
    # the whole distinction: an assumption break or an unclassified crash is
    # our code or the page's shape being wrong, and says nothing about the
    # server's health. Only a transient counts against it.
    BREAKER_FAILURE_OUTCOMES: ClassVar[frozenset[obs.Outcome]] = frozenset(
        {obs.Outcome.TRANSIENT}
    )

    def __init__(
        self, worker_id: int, collaborators: RunCollaborators
    ) -> None:
        """Bind the worker to the run's collaborators.

        Args:
            worker_id: The id the pool assigned.
            collaborators: The run's shared collaborators; the aliases
                below are the subclass extension surface.
        """
        self.worker_id = worker_id
        self.collaborators = collaborators
        # Aliases for the extension surface (see the class docstring):
        # subclasses read these names directly.
        self._queue = collaborators.queue
        self._transport = collaborators.transport
        self._rate_limiters = collaborators.rate_limiters
        # One breaker shared pool-wide, so the failure count is a run-level
        # signal; the default NoopBreaker (direct construction in tests and
        # minimal hosts) never blocks and hears nothing.
        self._circuit_breaker = collaborators.circuit_breaker
        self._executor = collaborators.executor
        self._storage = collaborators.storage
        self._stop_event = collaborators.stop_event
        self._scraper = collaborators.scraper
        self._archive_handler = collaborators.archive_handler
        self._compactors = collaborators.compactors
        self._error_sink = collaborators.error_sink
        speculation = collaborators.speculation
        self._track_speculation: _TrackOutcome | None = (
            speculation.track_outcome if speculation is not None else None
        )
        self._speculation_stopped: Callable[[Request], bool] | None = (
            speculation.has_stopped if speculation is not None else None
        )
        # Whether the request currently in flight reached the server. Set the
        # moment a resolve returns and read by _report_outcome at the end of
        # the request; instance state rather than a parameter because the
        # evidence appears mid-``_execute_one`` but is reported from
        # ``_handle_one``'s finally, and a worker runs one request at a time.
        self._server_answered = False
        # The request in hand's turn in its rate-limit lane: reserved when
        # the request is claimed (or taken at the gate, for a strictly
        # serial worker), started at the gate, finished with the response.
        # Its limiter hears the request's HTTP feedback. None for a request
        # that takes no turn (pre-resolved) or has not reached the gate.
        self._turn: Turn | None = None
        # The lanes the last claim attempt could not ask for, because they
        # were not ready then: what an idle worker waits on.
        self._lanes_not_asked: list[str] = []

    @property
    def _strictly_serial(self) -> bool:
        """Whether the scraper requires strictly-serial processing."""
        return (
            DriverRequirement.STRICTLY_SERIAL
            in self._scraper.driver_requirements
        )

    async def run(self) -> None:
        """Process requests until shutdown or the queue is durably empty."""
        # Bind the scraper label for this worker task's whole lifetime so even
        # the dequeue path's DB-lock waits are attributed. The contextvar is
        # per-task (each worker is its own asyncio.Task), so this does not bleed
        # across workers.
        with obs.labeled(scraper=self._scraper.__class__.__name__):
            try:
                await self._run_loop()
            finally:
                await self._transport.release(self.worker_id)

    async def _claim_once(self) -> Dequeued | None:
        """Claim the most urgent request whose lane can send it now.

        Gate, then claim: only lanes with a slot open are asked for, so a
        request is never held while its lane makes it wait, and a slow lane
        cannot park the pool. The claimed request's turn in its lane is
        reserved before the claim lock is let go, so two workers never claim
        for the same slot.

        A ``STRICTLY_SERIAL`` worker claims the most urgent request whatever
        its lane and waits for the lane at the gate instead: there, order
        matters more than throughput.

        A pre-resolved request is never sent, so it takes no turn and waits
        for no lane: it is claimed even when no lane is ready.

        Returns:
            The claimed request, or ``None`` when no ready lane has one and
            no pre-resolved request is waiting.
        """
        if self._strictly_serial:
            return await self._queue.get_next_request()
        limiters = self._rate_limiters
        async with limiters.claim_lock:
            ready = limiters.ready_lanes()
            self._lanes_not_asked = [
                name for name in limiters if name not in ready
            ]
            # With no lane ready this still asks: a pre-resolved request
            # is claimed whatever its lane.
            if len(ready) == len(limiters):
                result = await self._queue.get_next_request()
            else:
                result = await self._queue.get_next_request(ready)
            if result is None:
                return None
            _, request, _, preresolved = result
            # A pre-resolved request is never sent, so it takes no turn. A
            # lane this run does not have is left for the gate to refuse,
            # where the failure lands on the request's row.
            limiter = limiters.find_for_request(request)
            if limiter is not None and not preresolved:
                self._turn = limiter.reserve()
            return result

    async def _dequeue_next(self) -> Dequeued | None:
        """Claim the next request, riding out transient SQLite lock errors.

        The pool is pinned — a worker that raises is never replaced — so an
        ``OperationalError`` escaping here permanently costs the run a worker
        over what is usually a momentary contention. Retry a few times first;
        a lock that outlives the whole ladder is a real problem and still
        propagates.

        Returns:
            The claimed request, or ``None`` when nothing is claimable,
            exactly as :meth:`_claim_once` does — including when a retry
            was cut short by shutdown, which the caller re-checks.
        """
        attempts = len(self.DEQUEUE_RETRY_DELAYS_S) + 1
        for attempt, delay in enumerate(self.DEQUEUE_RETRY_DELAYS_S, start=1):
            try:
                return await self._claim_once()
            except OperationalError as exc:
                logger.warning(
                    "Worker %d could not dequeue (attempt %d/%d), retrying "
                    "in %.1fs: %s",
                    self.worker_id,
                    attempt,
                    attempts,
                    delay,
                    exc,
                )
            if await sleep_unless_stopped(self._stop_event, delay):
                return None
        return await self._claim_once()

    async def _wait_for_lane(self, timeout: float) -> None:
        """Sleep until a lane the last claim could not ask for is ready.

        Those are the lanes whose requests that claim left behind; one may
        have become ready since, in which case there is nothing to wait
        for. Looks only at the limiters, so a lane held by a long response
        is watched without touching the database.

        Args:
            timeout: Give up after this many seconds, to look at the queue
                again: work may turn up in a lane that is ready.
        """
        limiters = self._rate_limiters
        waiting = self._lanes_not_asked
        deadline = time.monotonic() + timeout
        while waiting and all(
            limiters[name].ready_in() != 0 for name in waiting
        ):
            wait = limiters.next_ready_in(waiting)
            if wait is None:
                wait = RateLimiter.BUSY_POLL_INTERVAL_S
            wait = min(wait, deadline - time.monotonic())
            if wait <= 0:
                return
            if await sleep_unless_stopped(self._stop_event, wait):
                return

    def _end_turn(self) -> None:
        """Finish and drop the request in hand's lane turn, if it has one."""
        turn, self._turn = self._turn, None
        if turn is not None:
            turn.finish()

    async def _run_loop(self) -> None:
        """The dequeue/handle loop, run inside the scraper label scope."""
        while not self._stop_event.is_set():
            result = await self._dequeue_next()
            if result is None:
                if self._stop_event.is_set():
                    return
                # No request is claimable right now. That can mean the queue
                # is truly drained, OR that the only remaining work is
                # retries still in their backoff window (pending rows with
                # a future started_at, which the dequeue skips), OR that a
                # sibling worker holds a request in flight whose step
                # may yet enqueue children, OR that what is pending sits in
                # a rate-limit lane that cannot send yet. The pool is
                # pinned — a retired worker is never replaced — so only
                # retire when none of those can produce work: nothing
                # pending now or later AND nothing in flight. Otherwise
                # sleep and re-check, never longer than the poll interval.
                delay = await self._queue.seconds_until_next_pending()
                if delay is None:
                    if self._queue.in_flight_count == 0:
                        return  # drained: nothing pending, nothing in flight
                    delay = self.IN_FLIGHT_POLL_INTERVAL_S
                idle_start = time.monotonic()
                if delay > 0 or self._strictly_serial:
                    await sleep_unless_stopped(
                        self._stop_event,
                        min(delay, self.IN_FLIGHT_POLL_INTERVAL_S),
                    )
                else:
                    # Pending and past its backoff, yet not claimed: its
                    # lane is what it waits on.
                    await self._wait_for_lane(self.IN_FLIGHT_POLL_INTERVAL_S)
                # The pinned pool's utilization signal: time this worker sat
                # with nothing claimable. Compare against
                # request.duration{phase=total} to size num_workers.
                obs.instruments().worker_idle.record(
                    time.monotonic() - idle_start, obs.current_labels()
                )
                continue
            request_id, request, parent_request_id, preresolved = result
            try:
                await self._handle_one(
                    request_id, request, parent_request_id, preresolved
                )
            except asyncio.CancelledError:
                # Hand the row back before the claim is released below: left
                # in progress, no sibling could claim it, and the pool would
                # drain around it.
                try:
                    await self._queue.release_request(request_id)
                except Exception:
                    logger.exception(
                        "Worker %d could not release cancelled request %d; "
                        "the next resume will",
                        self.worker_id,
                        request_id,
                    )
                raise
            finally:
                # Balance get_next_request's in-flight claim on every exit —
                # including halt/cancel — so idle siblings never wait on a
                # request nobody is handling. The lane turn likewise: a
                # ``_handle_one`` override that never reaches the gate
                # must not leave its lane reserved.
                self._end_turn()
                self._queue.request_done()

    async def _handle_one(
        self,
        request_id: int,
        request: Request,
        parent_request_id: int | None,
        preresolved: bool = False,
    ) -> None:
        """Lease, gate, resolve, persist, and route failures for one request.

        Args:
            request_id: The dequeued request's row id.
            request: The request to handle.
            parent_request_id: Its parent's row id, if it has one.
            preresolved: Whether its response was stored at enqueue time.

        Raises:
            RequestFailedHalt: If the failure stops the whole run.
        """
        # Compute the target step up front so it labels the whole request span
        # (and every phase/metric under it), including failure paths.
        step_name = self._step_name(request)
        outcome = obs.Outcome.OK
        # A pre-resolved request and a skipped archive download do no network
        # I/O, so neither is evidence the site is up; ``_execute_one`` flips
        # this the moment a real resolve returns.
        self._server_answered = False
        with (
            obs.labeled(step=step_name),
            obs.request_span(
                scraper=self._scraper.__class__.__name__,
                step=step_name,
            ) as span,
        ):
            try:
                if preresolved:
                    await self._execute_preresolved(
                        request_id, request, step_name
                    )
                else:
                    await self._execute_one(
                        request_id,
                        request,
                        parent_request_id,
                        step_name,
                    )
            except RequestFailedHalt:
                outcome = obs.Outcome.HALT
                raise  # propagate, stops the run
            except TransientException as e:
                outcome = obs.Outcome.TRANSIENT
                await self._handle_transient(request_id, request, e)
            except SpeculationHTTPFailure as e:
                outcome = obs.Outcome.SPECULATION_HTTP
                self._server_answered = True
                await self._handle_speculation_http(request_id, request, e)
            except PersistentHTTPResponseException as e:
                outcome = obs.Outcome.PERSISTENT_HTTP
                # A pre-resolved response was captured earlier, so it says
                # nothing about the server now.
                self._server_answered = not preresolved
                # Classifier said this status is persistent: no retry. Persist
                # the observed response (body/headers travel on the exception)
                # so the failure is inspectable from the run db.
                logger.warning(
                    "Worker %d persistent HTTP %s on request %d: %s",
                    self.worker_id,
                    e.status_code,
                    request_id,
                    e.url,
                )
                if e.debug_response is not None:
                    await self._storage.store_response(
                        request_id, e.debug_response, step_name
                    )
                await self._fail_request(request_id, e, e.url)
            except PersistentException as e:
                outcome = obs.Outcome.PERSISTENT
                # A scraper assumption or config violation: the site (or the
                # scraper) is wrong in a way retrying cannot fix, and it is
                # not server distress — so no retry and no breaker signal.
                # The traceback is the point here (unlike the HTTP arm above,
                # where the status says everything): it names the scraper
                # line whose assumption broke.
                logger.warning(
                    "Worker %d persistent failure on request %d: %s",
                    self.worker_id,
                    request_id,
                    e,
                    exc_info=True,
                )
                await self._fail_request(
                    request_id, e, self._request_url(request)
                )
            except Exception as e:
                outcome = obs.Outcome.ERROR
                logger.exception(
                    "Worker %d error processing request %d",
                    self.worker_id,
                    request_id,
                )
                await self._fail_request(
                    request_id, e, self._request_url(request)
                )
            finally:
                self._report_outcome(outcome)
                self._end_turn()
                span.set_attribute("jkent.outcome", outcome)

    async def _execute_preresolved(
        self,
        request_id: int,
        request: Request,
        step_name: str,
    ) -> None:
        """Run a pre-resolved request's step without the transport.

        The response was stored at enqueue time (promoted from a captured
        incidental sub-request), so there is no lease, no rate-limit turn, and
        no network I/O: load the stored response and run the step.
        ``store_response=False`` because the row already holds it.

        Args:
            request_id: The request's row id.
            request: The pre-resolved request.
            step_name: The step to run it through.

        Raises:
            RuntimeError: If the row carries no stored response, which is a
                bug in the enqueue path rather than a retryable condition.
            PersistentHTTPResponseException: If the scraper's classifier
                does not accept the stored response.
        """
        response = await self._storage.load_preresolved_response(
            request_id, request
        )
        if response is None:
            # preresolved implies a stored response; a missing one is a bug in
            # the enqueue path, not a retryable condition.
            raise RuntimeError(
                f"pre-resolved request {request_id} has no stored response"
            )
        # Promotion takes any capture that got a response, so the scraper's
        # classifier has not seen this one yet. A captured response cannot
        # be fetched again, so even a transient verdict is final; the row
        # already holds the body, so none travels on the exception.
        verdict = self._scraper.classify(
            response.status_code, response.headers, response.content
        )
        if verdict is not HTTPCodeType.SUCCESSFUL:
            raise PersistentHTTPResponseException(
                response.status_code, response.url
            )
        with obs.phase(obs.Phase.STEP):
            await self._executor.complete_request(
                request_id,
                response,
                request,
                step_name,
                page=None,
                store_response=False,
            )
        # The row holds a response body like any fetched one, so it counts
        # toward the step's compactor too.
        await self._record_for_compactor(step_name)

    async def _handle_transient(
        self, request_id: int, request: Request, e: TransientException
    ) -> None:
        """Route a transient failure: persist debug snapshot, retry or fail."""
        # The breaker is told by _report_outcome, not here — every arm reports
        # through the one table.
        # Whatever the transport observed before failing — a classified HTTP
        # error's body, or the partial DOM snapshotted before a timeout —
        # arrives in one shape on the exception. Persist it for debugging
        # before the retry; the next attempt (or a success) overwrites it.
        debug_response = e.debug_response
        if debug_response is not None:
            await self._storage.store_response(
                request_id,
                debug_response,
                self._step_name(request),
            )
        retry_delay = await self._storage.handle_retry(request_id, e)
        if retry_delay is None:
            # Max backoff exceeded (or no retry state): give up — mark
            # failed and store the error.
            await self._fail_request(request_id, e, self._request_url(request))
            return
        # A retry rate that climbs with worker count is server pushback —
        # the counter-signal against raising num_workers.
        obs.instruments().request_retries.add(1, obs.current_labels())
        if self._strictly_serial:
            # Strict serialization: idle until the just-scheduled retry is
            # ready rather than pulling other pending work. Stop-event-aware
            # so a shutdown during the wait stays prompt.
            await sleep_unless_stopped(self._stop_event, retry_delay)

    async def _handle_speculation_http(
        self, request_id: int, request: Request, e: SpeculationHTTPFailure
    ) -> None:
        """Route a persistent-HTTP result on a speculative probe."""
        track_speculation = self._track_speculation
        if not request.is_speculative or track_speculation is None:
            # SpeculationHTTPFailure only makes sense for a speculative
            # probe with a tracker wired up. If it ever reaches a
            # non-speculative request (or one with no tracker), do NOT
            # silently mark it completed — that would record a persistent
            # HTTP failure as a success and drop it. Treat it as a failure.
            logger.warning(
                "Worker %d got SpeculationHTTPFailure on non-speculative "
                "request %d (HTTP %s): %s",
                self.worker_id,
                request_id,
                e.status_code,
                e.url,
            )
            await self._fail_request(request_id, e, e.url)
        else:
            # Persistent HTTP on a speculative probe: a miss (not an error).
            # Store what came back with its outcome, then mark complete. No
            # retry, no step, no error row.
            logger.info(
                "Worker %d speculation probe HTTP %s on request %d: %s",
                self.worker_id,
                e.status_code,
                request_id,
                e.url,
            )
            # Status alone where the transport observed no body.
            response = e.debug_response or Response(
                status_code=e.status_code,
                headers={},
                content=b"",
                text="",
                url=e.url,
                request=request,
            )
            # The classifier refused it, even where the status is 2xx: it
            # sees the body, so a soft-error page can come back 200.
            await self._store_miss(
                request_id,
                request,
                response,
                await track_speculation(request, response, rejected=True),
            )

    async def _store_miss(
        self,
        request_id: int,
        request: Request,
        response: Response,
        outcome: SpeculationOutcome | None,
    ) -> None:
        """Store a probe that found nothing, and complete it without its step."""
        await self._storage.store_response(
            request_id, response, self._step_name(request), outcome
        )
        await self._storage.mark_request_completed(request_id)

    async def _execute_one(
        self,
        request_id: int,
        request: Request,
        parent_request_id: int | None,
        step_name: str,
    ) -> None:
        """The success path: lease, gate, resolve, persist, run step.

        Failures propagate to :meth:`_handle_one`, which routes them by the
        exception taxonomy.

        Sets :attr:`_server_answered` as soon as a resolve returns, so
        :meth:`_report_outcome` can credit the breaker even when a later step
        (the step) is what failed.

        Raises:
            HTTPResponseAssumptionException: A classified transient HTTP
                failure of the resolve, once its lane has heard it.
            PersistentHTTPResponseException: A persistent one, likewise.
            SpeculationHTTPFailure: A persistent one on a probe, likewise.
        """
        # Everything before the resolve is pre-execute wait: the lease (a
        # poisoned browser handle is rebuilt there, which can take seconds),
        # the archive pre-check and the gates. See the restamp below.
        waiting_since = time.monotonic()
        # A probe queued before its template stopped is not worth a fetch:
        # complete it unfetched, before it takes a lease or a gate slot.
        if (
            request.is_speculative
            and self._speculation_stopped is not None
            and self._speculation_stopped(request)
        ):
            await self._storage.mark_request_completed(
                request_id,
                speculation_outcome=SpeculationOutcome.TERMINATED_EARLY,
            )
            return
        is_archive = request.archive
        # Archive pre-check before the lease and the gates: a skipped
        # download does no network I/O, so it needs no handle and must not
        # use up its lane's turn.
        archive_decision: ArchiveDecision | None = None
        if is_archive:
            archive_decision = await self._archive_should_download(request)
        page: AutowaitPage | None = None
        flush_captures: Callable[[], Awaitable[None]] | None = None
        if archive_decision is not None and not archive_decision.download:
            response: Response = self._skipped_archive_response(
                request, archive_decision
            )
        else:
            # Lease at the top of each attempt; a poisoned handle is rebuilt
            # here. acquire can raise TransientException — same handling as
            # resolve below.
            handle: WorkerHandle = await self._transport.acquire(
                self.worker_id
            )
            queued = QueuedRequest(
                request=request,
                request_id=request_id,
                parent_request_id=parent_request_id,
            )

            # Gate outside the timed region. Circuit breaker first: an open
            # circuit must not move the lane's clock, and when it closes the
            # limiter re-spaces the released workers. The turn was reserved
            # when the request was claimed, so starting it normally returns
            # at once; with none reserved (a strictly serial worker, or a
            # direct call) the request waits for its lane here. The same
            # limiter hears the outcome (``_report_rate_feedback``). The ``none``
            # lane and replay pace through a NoopRateLimiter.
            with obs.phase(obs.Phase.CIRCUIT_BREAKER_GATE):
                await self._circuit_breaker.gate()
            with obs.phase(obs.Phase.RATE_LIMITER_GATE):
                if self._turn is None:
                    limiter = self._rate_limiters.for_request(request)
                    self._turn = await limiter.gate(request)
                else:
                    await self._turn.start(request)

            # Re-stamp the persisted start after the gate so a DB-derived
            # duration reflects the execute region, not time spent leasing a
            # handle or waiting for the lane (started_at was stamped at
            # dequeue) — but only when that actually took time; an
            # immediate pass-through leaves the dequeue stamp accurate and
            # skips the write.
            if (
                time.monotonic() - waiting_since
                >= self.RESTAMP_MIN_GATE_WAIT_S
            ):
                await self._queue.restamp_request_start(request_id)

            try:
                with obs.phase(obs.Phase.TRANSPORT_RESOLVE):
                    if is_archive:
                        response = await self._resolve_archive(handle, queued)
                    else:
                        response = await self._transport.resolve(
                            handle,
                            queued,
                            await_conditions=self._await_conditions(step_name),
                        )
            except (
                HTTPResponseAssumptionException,
                PersistentHTTPResponseException,
                SpeculationHTTPFailure,
            ) as e:
                # The lane hears a classified HTTP failure the moment it
                # arrives, before the turn ends and before any retry
                # bookkeeping: other workers pace on it from then on, and
                # an adaptive pause runs from the response, not from after
                # a serial worker's retry idle.
                self._report_rate_feedback(e)
                raise
            finally:
                # The lane's turn ends with the response, or without one: a
                # reactive lane rests from here, not from the end of the
                # step.
                if self._turn is not None:
                    self._turn.finish()

            # The site responded. Record it before the step runs: what the
            # step makes of the response is not the server's doing.
            self._server_answered = True
            # A Playwright WorkerPage handle carries a live ``.page`` (for
            # autowait); the ``WorkerHandle`` default is None, which is what
            # HTTP/replay noop handles hand back.
            page = handle.page
            flush_captures = handle.flush_captures

        # Track speculation outcome for @speculate requests before the
        # step runs (on the success path).
        speculation_outcome: SpeculationOutcome | None = None
        if request.is_speculative and self._track_speculation is not None:
            speculation_outcome = await self._track_speculation(
                request, response
            )

        if speculation_outcome in _MISSES:
            # A 2xx the scraper's actually_successful rejects: the page is
            # not the record, so keep it but run no step on it.
            await self._store_miss(
                request_id, request, response, speculation_outcome
            )
        else:
            # Persist + run step + mark complete.
            with obs.phase(obs.Phase.STEP):
                await self._executor.complete_request(
                    request_id,
                    response,
                    request,
                    step_name,
                    page=page,
                    flush_captures=flush_captures,
                    speculation_outcome=speculation_outcome,
                )

        # Count toward the step's compactor — only requests that store a
        # response body; archive requests persist file metadata only.
        if not is_archive:
            await self._record_for_compactor(step_name)

    def _skipped_archive_response(
        self, request: Request, decision: ArchiveDecision
    ) -> ArchiveResponse:
        """A synthetic response pointing at an already-stored file.

        Args:
            request: The archive request whose download was skipped.
            decision: The archive handler's skip verdict.

        Returns:
            The archive response, pointing at the existing file.
        """
        return ArchiveResponse(
            status_code=200,
            headers={},
            content=b"",
            text="",
            url=request.request.url,
            request=request,
            file_url=decision.file_url,
        )

    async def _resolve_archive(
        self, handle: WorkerHandle, queued: QueuedRequest
    ) -> ArchiveResponse:
        """Download an archive request into an ``ArchiveResponse``.

        Streams the body via the transport, saves it through the archive
        handler — which reports the size and SHA-256 it measured on the way
        to storage, and verifies them against whatever the response headers
        promised — and releases the transport-side backing with
        ``finish_archiving``.

        Args:
            handle: The worker's transport handle.
            queued: The leased archive request.

        Returns:
            The archive response, pointing at the stored file.
        """
        request = queued.request
        stream: ArchiveStream = await self._transport.resolve_archive(
            handle, queued
        )
        try:
            written = await self._archive_handler.save_stream(
                url=request.request.url,
                deduplication_key=request.effective_deduplication_key,
                expected_type=request.expected_type,
                headers=stream.headers,
                chunks=aiter(stream),
            )
        finally:
            await self._transport.finish_archiving(stream)

        return ArchiveResponse(
            status_code=stream.status_code,
            headers=dict(stream.headers),
            content=b"",
            text="",
            # Where the body came from, after any redirect, as a fetched
            # response records it.
            url=stream.url,
            request=request,
            file_url=written.file_url,
            file_size=written.file_size,
            content_hash=written.content_hash,
        )

    async def _archive_should_download(
        self, request: Request
    ) -> ArchiveDecision:
        """Consult the archive handler's ``should_download`` for ``request``.

        Args:
            request: The archive request about to be fetched.

        Returns:
            The handler's download-or-skip decision.
        """
        return await self._archive_handler.should_download(
            url=request.request.url,
            deduplication_key=request.effective_deduplication_key,
            expected_type=request.expected_type,
        )

    def _step_name(self, request: Request) -> str:
        """Resolve the request's step to its method name.

        Args:
            request: The request whose target step is wanted.

        Returns:
            The step's method name.
        """
        step = request.step
        if isinstance(step, str):
            return step
        return step.__name__

    def _await_conditions(self, step_name: str) -> Sequence[AwaitCondition]:
        """Derive resolve await-conditions from the target step's await_list.

        Args:
            step_name: The target step's method name.

        Returns:
            The conditions ``resolve`` must wait on, empty if there are
            none.
        """
        if not step_name:
            return ()
        step = self._scraper.get_step(step_name)
        metadata = get_step_metadata(step)
        if metadata is None:
            return ()
        return tuple(metadata.await_list)

    async def _record_for_compactor(self, step_name: str) -> None:
        """Count one completed request toward its step's compactor, if any."""
        if step_name:
            await self._compactors.record(step_name)

    def _report_outcome(self, outcome: obs.Outcome) -> None:
        """Tell the circuit breaker how one request went.

        The single breaker notification site, reached from ``_handle_one``'s
        ``finally`` so every arm — including ones added later — reports
        exactly once. Two independent facts decide the signal:

        * :attr:`_server_answered` — the site responded at all. That is
          availability evidence whatever happened next, so a 200 whose
          step then raised an assumption error still resets the
          breaker's consecutive-failure count. The server is not the thing
          that broke.
        * :attr:`BREAKER_FAILURE_OUTCOMES` — the outcome is server distress.

        Neither, and the breaker hears nothing: a skipped archive download
        and a pre-resolved request never touched the network, and an
        unclassified crash before a resolve says nothing about the site.

        The rate limiter's feedback is not here: it is time-sensitive, so
        :meth:`_report_rate_feedback` reports it where the resolve fails.

        Speculation tracking and compactor accounting are deliberately NOT
        here: both are success-path-only and both are order-sensitive
        (speculation must be recorded *before* the step runs, since
        the step can enqueue further probes; the compactor counts
        *after*). Reporting them post-hoc alongside the breaker would
        silently reorder them.
        """
        if self._server_answered:
            self._circuit_breaker.record_success()
        elif outcome in self.BREAKER_FAILURE_OUTCOMES:
            self._circuit_breaker.record_failure()

    def _report_rate_feedback(
        self,
        exc: HTTPResponseAssumptionException
        | PersistentHTTPResponseException
        | SpeculationHTTPFailure,
    ) -> None:
        """Tell the request's lane about a classified HTTP failure.

        The lane hears the status and any Retry-After so an adaptive
        limiter can slow it down; static limiters inherit the no-op
        default. The persistent kinds matter too: a scraper that
        reclassifies 429 as persistent is still being throttled. A turn
        that never started means the request was never sent, so it has no
        HTTP outcome to report.

        Args:
            exc: The failure the resolve raised.
        """
        turn = self._turn
        if turn is not None and turn.started:
            turn.limiter.record_response(
                exc.status_code,
                retry_after=exc.retry_after,
                url=exc.url,
                sent_at=turn.started_at,
            )

    async def _fail_request(
        self, request_id: int, exc: Exception, request_url: str | None
    ) -> None:
        """Report ``request_id`` as terminally failed because of ``exc``.

        Forwards to the run's
        :meth:`~jkent.driver.unified_driver.persistence.ErrorSink.request_failed`.
        The default sink
        (:class:`~jkent.driver.unified_driver.persistence.RowOnlyErrorSink`)
        marks the row and files nothing.
        """
        await self._error_sink.request_failed(
            request_id, exc, request_url=request_url
        )

    async def _store_error_for(
        self, exc: Exception, request_id: int, request_url: str | None
    ) -> None:
        """File an error without changing the request's status.

        For a failure the caller routes some other way — a replay host
        stubs the row and walks to a reseedable anchor — where the diagnosis is
        still worth keeping. The terminal report is :meth:`_fail_request`.
        """
        await self._error_sink.record(
            exc, request_id=request_id, request_url=request_url
        )

    def _request_url(self, request: Request) -> str | None:
        """Best-effort URL for error reporting.

        Args:
            request: The request to read a URL off.

        Returns:
            Its URL, or ``None`` if it carries none.
        """
        try:
            return request.request.url
        except AttributeError:
            return None
