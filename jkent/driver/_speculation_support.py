"""Shared speculation logic for the driver's speculative dispatch.

A speculative request can be dispatched in different ways — synchronously or
via an async queue/DB insert — so the seed/extend/track machinery lives here
and a consumer subclasses the mixin and implements its two hooks,
``_enqueue_speculative`` and ``_persist``.
"""

from __future__ import annotations

import abc
import asyncio
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from jkent.common.exceptions import ScraperConfigError
from jkent.common.scraper import inherit_step_metadata
from jkent.common.speculative import Speculative
from jkent.data_types import (
    BaseScraper,
    Request,
    Response,
)
from jkent.driver.database_engine.enums import SpeculationOutcome
from jkent.driver.database_engine.sql_manager import SeedParams

logger = logging.getLogger(__name__)


@dataclass
class SpeculationState:
    """Tracks speculation state for a single speculative template.

    Each template (one per param invocation of a speculative entry)
    gets its own SpeculationState, keyed by ``{func_name}:{param_index}``.

    Attributes:
        func_name: State key: ``{entry_name}:{param_index}``.
        template: The Speculative instance (template for from_int calls).
        param_index: Position of this invocation in the params list.
        base_func_name: The actual method name on the scraper.
        highest_successful_id: Highest ID that returned a successful response,
            or None before any has. Outcomes are counted only for IDs past it
            (see :meth:`is_past_highest_success`); None is below every ID.
        consecutive_failures: Advance-window misses beyond
            highest_successful_id, counted as they arrive rather than by
            ID: the pool completes probes out of order, so a run of
            misses that a later success turns out to sit below still
            counts, and ``stopped`` is absorbing. Seed-range IDs never
            count: they are the caller's own request, not the driver's
            guesses, so a gap among them says nothing about where the
            IDs end.
        current_ceiling: Highest ID currently seeded to the queue, or None
            before the state has been seeded.
        stopped: True when the advance window is closed: max_gap
            consecutive window misses reached, max_gap == 0, or the
            template does not advance at all. It retires queued *window*
            probes only — seed-range IDs were asked for explicitly and are
            always fetched (see :meth:`AsyncSpeculationSupport.has_stopped`).
        tracking_id: Row id of this state's ``speculation_tracking`` entry,
            which every probe built from the template points at. Set by
            :meth:`AsyncSpeculationSupport._bind`, when the state is first
            saved (before its first probe is enqueued) or loaded on resume,
            so it is None only for a state that has never been persisted.
    """

    func_name: str
    template: Speculative
    param_index: int
    base_func_name: str = ""
    highest_successful_id: int | None = None
    consecutive_failures: int = 0
    current_ceiling: int | None = None
    stopped: bool = False
    tracking_id: int | None = None

    def is_past_highest_success(self, speculative_id: int) -> bool:
        """Whether *speculative_id* lies beyond the highest success so far.

        Every ID is past a state with no success yet.

        Args:
            speculative_id: The probe ID to compare against the frontier.

        Returns:
            Whether the ID is beyond the highest success recorded.
        """
        return (
            self.highest_successful_id is None
            or speculative_id > self.highest_successful_id
        )

    def seed_plan(self) -> tuple[list[int], int, bool]:
        """Return (ids_to_seed, new_ceiling, stopped) for this state.

        The advance window is the ``max_gap`` IDs past the frontier: the end of
        the seed range, or the highest success if that is further. Resume-aware:
        when ``current_ceiling`` is None (a state never seeded) this reduces to
        plain seeding; otherwise (a persistent resume) it skips IDs at or below
        the ceiling, which are already queued or answered. The window is not
        re-anchored at the ceiling, so reopening a run with no new outcome plans
        nothing.

        Returns:
            The IDs to seed, the new ceiling, and whether the advance window
            is closed (``stopped``) — a template that does not advance is
            stopped from the start; its seed range is still fetched.
        """
        template = self.template
        seed_ids = template.seed_range()
        gap = template.max_gap()

        resume_floor = (
            seed_ids.start
            if self.current_ceiling is None
            else self.current_ceiling + 1
        )
        seed_ids_to_run = [n for n in seed_ids if n >= resume_floor]

        window_start = max(seed_ids.start, seed_ids.stop)
        if self.highest_successful_id is not None:
            window_start = max(window_start, self.highest_successful_id + 1)
        window = (
            range(max(window_start, resume_floor), window_start + gap)
            if template.should_advance and gap > 0
            else None
        )

        if window is not None:
            ids = seed_ids_to_run + list(window)
            new_ceiling = max(window_start + gap, resume_floor) - 1
            stopped = False
        else:
            ids = seed_ids_to_run
            new_ceiling = max(window_start, resume_floor) - 1
            stopped = True

        return ids, new_ceiling, stopped


def discover_speculate_functions(
    scraper: BaseScraper[Any],
) -> dict[str, SpeculationState]:
    """Build initial SpeculationState for every discovered template.

    Looks up templates from ``scraper._speculation_templates`` (populated
    by ``initial_seed()``). Each template at index *i* becomes a
    ``SpeculationState`` keyed by ``{func_name}:{i}``.

    ``initial_seed()`` is a generator, so on a fresh run the templates
    exist only once the entry requests it yields have been drained: call
    this after seeding, not alongside it, or it finds nothing. A resume
    drains nothing and loads the states from the database instead (see
    ``SpeculationManager.load``).

    Args:
        scraper: The scraper whose templates were discovered.

    Returns:
        The initial state for every template, keyed ``{func_name}:{i}``.
    """
    state: dict[str, SpeculationState] = {}
    templates = getattr(scraper, "_speculation_templates", {})

    for entry_info in scraper.list_speculative_entries():
        func_templates = templates.get(entry_info.func_name, [])
        for i, template in enumerate(func_templates):
            key = f"{entry_info.func_name}:{i}"
            state[key] = SpeculationState(
                func_name=key,
                template=template,
                param_index=i,
                base_func_name=entry_info.func_name,
            )
    return state


def get_entry_requests(
    scraper: BaseScraper[Any],
    seed_params: SeedParams | None,
) -> Iterator[Request]:
    """Return the initial entry requests for queue initialization.

    If ``seed_params`` is set, dispatches those via ``initial_seed()``.
    Otherwise invokes every parameterless, non-speculative ``@entry``
    method. A scraper with neither cannot be started without
    ``seed_params``: its entries all need arguments (or are speculative
    templates), so this raises rather than seeding nothing.

    Not itself a generator: the configuration check below is a fact about
    the scraper, so it is raised from the call rather than deferred to the
    first request pulled off the result.

    Raises:
        ScraperConfigError: No ``seed_params`` and no parameterless entry.
    """
    if seed_params is not None:
        return scraper.initial_seed(seed_params)
    entries = scraper.list_entries()
    invocations: SeedParams = [
        {entry_info.func_name: {}}
        for entry_info in entries
        if not entry_info.speculative and not entry_info.param_types
    ]
    if not invocations:
        names = [e.func_name for e in entries]
        raise ScraperConfigError(
            f"{type(scraper).__name__} has no parameterless @entry method to "
            f"seed from (entries: {names or 'none'}); pass seed_params or "
            "add an @entry that takes no arguments"
        )
    return scraper.initial_seed(invocations)


def build_speculative_request(
    scraper: BaseScraper[Any],
    spec_state: SpeculationState,
    n: int,
) -> Request:
    """Construct the speculative request for a given template ID.

    ``spec_state.tracking_id`` must already be set — a probe carries a
    foreign key to its tracking row, so the row is upserted before any
    request that references it is built (see ``AsyncSpeculationSupport.seed``).

    Args:
        scraper: The scraper the entry function belongs to.
        spec_state: The template's state, already persisted.
        n: The template ID to make concrete.

    Returns:
        The speculative request for ID ``n``.

    Raises:
        AssertionError: If ``spec_state`` has no ``tracking_id`` yet.
    """
    tracking_id = spec_state.tracking_id
    if tracking_id is None:
        raise AssertionError(
            f"speculation state {spec_state.func_name!r} has no tracking row; "
            "it must be persisted before probes are built"
        )
    func = getattr(scraper, spec_state.base_func_name)
    speculative_param = scraper.find_speculative_param(
        spec_state.base_func_name
    )
    concrete = spec_state.template.from_int(n)
    request = inherit_step_metadata(
        scraper, func(**{speculative_param: concrete})
    )
    return request.speculative(tracking_id, n)


class AsyncSpeculationSupport(abc.ABC):
    """Async mixin: seed/extend/track over two hooks.

    ``_enqueue_speculative`` dispatches a probe; ``_persist`` saves a state
    and returns its tracking row id. Outcome tracking is serialised under
    ``_speculation_lock``, and the state is persisted inside that lock.

    Attributes:
        scraper: The scraper whose speculative entries build the probes.
        _speculation_state: One :class:`SpeculationState` per speculative
            template, keyed by its :attr:`SpeculationState.func_name`,
            ``{entry_name}:{param_index}``: the speculative entry's method
            name and the template's position among that entry's
            invocations in ``seed_params``. So ``fetch_case:0`` and
            ``fetch_case:1`` are two templates for the same entry, each with
            its own frontier, ceiling, and stop. The key is the state's
            durable identity: it is the ``speculation_tracking`` upsert key,
            and a resumed run merges stored progress into this dict by it.
            Populated by the consumer, from
            :func:`discover_speculate_functions` and the resume path.
        _by_tracking_id: The same states, keyed by tracking row id: how a
            dequeued probe finds its template. Kept by :meth:`_bind`, the
            one place a ``tracking_id`` is set.
        _speculation_lock: Serialises planning and outcome tracking.
    """

    def __init__(self, scraper: BaseScraper[Any]) -> None:
        """Start with no states; the consumer populates them.

        Args:
            scraper: The scraper whose speculative entries build the probes.
        """
        self.scraper = scraper
        self._speculation_state: dict[str, SpeculationState] = {}
        self._by_tracking_id: dict[int, SpeculationState] = {}
        self._speculation_lock = asyncio.Lock()

    @abc.abstractmethod
    async def _enqueue_speculative(self, request: Request) -> None:
        """Dispatch one speculative probe."""

    @abc.abstractmethod
    async def _persist(self, spec_state: SpeculationState) -> int:
        """Save *spec_state* and return its tracking row id."""

    def _bind(self, spec_state: SpeculationState, tracking_id: int) -> None:
        """Record that *spec_state* owns tracking row *tracking_id*.

        Args:
            spec_state: The state, stored or loaded.
            tracking_id: Its ``speculation_tracking`` row id.
        """
        spec_state.tracking_id = tracking_id
        self._by_tracking_id[tracking_id] = spec_state

    async def _save(self, spec_state: SpeculationState) -> None:
        """Persist *spec_state* and bind it to the row it was saved as."""
        self._bind(spec_state, await self._persist(spec_state))

    async def seed(self) -> None:
        """Seed the queue with the initial speculative probe window.

        Held under ``_speculation_lock`` per state: the plan is computed
        from the frontier and committed back to it, so an outcome landing
        between the two would otherwise be overwritten.
        """
        for spec_state in self._speculation_state.values():
            async with self._speculation_lock:
                if spec_state.stopped:
                    continue
                # A probe row carries a foreign key to the tracking row, so
                # the state is persisted (and its tracking_id set) before
                # any probe.
                await self._save(spec_state)
                ids, new_ceiling, stopped = spec_state.seed_plan()
                for n in ids:
                    request = build_speculative_request(
                        self.scraper, spec_state, n
                    )
                    await self._enqueue_speculative(request)
                spec_state.current_ceiling = new_ceiling
                spec_state.stopped = stopped
                # Record the ceiling now, so a resume before any outcome
                # arrives plans past it instead of probing the same IDs
                # again.
                await self._save(spec_state)

    async def _extend_speculation(self, spec_state: SpeculationState) -> None:
        if spec_state.stopped:
            return

        gap = spec_state.template.max_gap()

        # An unseeded state has no window to extend.
        ceiling = spec_state.current_ceiling
        if ceiling is None:
            return

        if not spec_state.is_past_highest_success(ceiling - gap):
            new_ceiling = ceiling + gap
            for n in range(ceiling + 1, new_ceiling + 1):
                request = build_speculative_request(
                    self.scraper, spec_state, n
                )
                await self._enqueue_speculative(request)
            spec_state.current_ceiling = new_ceiling

    def _tracked_state(self, request: Request) -> SpeculationState | None:
        """The state a probe reports to.

        Args:
            request: The dequeued speculative probe.

        Returns:
            The state the probe reports to, or ``None`` (logged) if it
            carries no tracking row or index.
        """
        if (
            request.speculation_tracking_id is None
            or request.speculative_index is None
        ):
            logger.warning(
                "Speculative probe %s has no tracking row or index; "
                "outcome not tracked",
                request.request.url,
            )
            return None
        spec_state = self._by_tracking_id.get(request.speculation_tracking_id)
        if spec_state is None:
            logger.warning(
                "No speculation state owns tracking row %d (probe %s); "
                "outcome not tracked",
                request.speculation_tracking_id,
                request.request.url,
            )
        return spec_state

    def has_stopped(self, request: Request) -> bool:
        """Whether ``request``'s template stopped probing before it ran.

        The worker asks before it fetches a dequeued probe: an
        *advance-window* probe queued when its template stopped is
        completed unfetched as
        :attr:`~SpeculationOutcome.TERMINATED_EARLY`. A probe is retired
        only when nothing we know says it exists: its ID is past the
        highest success and outside the seed range. A seed-range ID was
        asked for explicitly, and a template that cannot advance is
        stopped from the moment it is seeded; an ID below a success sits
        in a region the site has already answered for. Both are still
        fetched, as is a probe carrying a tracking row but no index, which
        :meth:`track_outcome` cannot attribute either. An untracked probe
        has no template to have stopped.

        Args:
            request: The dequeued probe.

        Returns:
            Whether its template stopped probing before it ran.
        """
        if not request.is_speculative:
            return False
        tracking_id = request.speculation_tracking_id
        if tracking_id is None:
            return False
        spec_state = self._by_tracking_id.get(tracking_id)
        if spec_state is None or not spec_state.stopped:
            return False
        speculative_id = request.speculative_index
        if speculative_id is None:
            # Same probe :meth:`track_outcome` calls untracked. Retiring it
            # here would complete it unfetched and silently, where fetching
            # it costs one request and logs a warning on the way through.
            return False
        return (
            speculative_id not in spec_state.template.seed_range()
            and spec_state.is_past_highest_success(speculative_id)
        )

    async def track_outcome(
        self, request: Request, response: Response, *, rejected: bool = False
    ) -> SpeculationOutcome | None:
        """Record a speculative probe outcome and extend/stop as needed.

        A 2xx that ``actually_successful`` accepts, and the scraper's
        ``classify`` did not reject, is a
        :attr:`~SpeculationOutcome.HIT`; anything else is a
        :attr:`~SpeculationOutcome.MISS`, or
        :attr:`~SpeculationOutcome.STOPPED` for the miss that stops the
        template. Only advance-window misses count toward the stop: a miss
        on an explicitly requested seed-range ID is recorded but never
        retires the template. A probe that cannot be tracked (no tracking
        fields, or a tracking row no loaded state owns) is logged and
        records nothing.

        Args:
            request: The probe.
            response: What came back for it.
            rejected: Whether ``classify`` already refused the response.
                It sees the body, so it can refuse a 200.

        Returns:
            The outcome recorded, for the worker to store with the probe;
            None for a probe that is not tracked.
        """
        if not request.is_speculative:
            return None
        spec_state = self._tracked_state(request)
        if spec_state is None:
            return None
        speculative_id = request.speculative_index
        assert speculative_id is not None  # checked by _tracked_state

        is_success = not rejected and 200 <= response.status_code < 300
        if is_success and not self.scraper.actually_successful(response):
            is_success = False

        async with self._speculation_lock:
            if is_success:
                outcome = SpeculationOutcome.HIT
                # A success below the frontier is a late answer to an
                # already-passed ID. It moves nothing: not the frontier,
                # not the failures counted past it, and not the ceiling,
                # since opening another window needs evidence about where
                # the live region now ends.
                if spec_state.is_past_highest_success(speculative_id):
                    spec_state.highest_successful_id = speculative_id
                    spec_state.consecutive_failures = 0
                    await self._extend_speculation(spec_state)
            else:
                outcome = SpeculationOutcome.MISS
                # Only an advance-window miss past the frontier is
                # evidence the IDs have run out; a seeded ID was asked
                # for outright and never counts.
                if (
                    speculative_id not in spec_state.template.seed_range()
                    and spec_state.is_past_highest_success(speculative_id)
                ):
                    spec_state.consecutive_failures += 1
                    gap = spec_state.template.max_gap()
                    if (
                        spec_state.consecutive_failures >= gap
                        and not spec_state.stopped
                    ):
                        spec_state.stopped = True
                        outcome = SpeculationOutcome.STOPPED

            await self._save(spec_state)
        return outcome
