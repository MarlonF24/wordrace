"""Constrained traversal with injectable readers for dictionary graph neighbours.

Traversal generators yield solutions whenever a cheaper route is discovered.
The shared runner enforces their execution limits and retains the latest solution
when its expansion allowance or timeout ends.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import (
    AsyncGenerator,
    Callable,
    Collection,
)
from contextlib import aclosing
from enum import Enum, auto
from typing import NamedTuple

from pydantic import (
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    validate_call,
)
from search_agent.environment import CALL_VALIDATION
from search_agent.search.contracts import (
    DEFAULT_EDGE_CONSTRAINTS,
    EdgeConstraints,
    LookupWord,
    MeetingResult,
)
from search_agent.search.generalised_search.contracts import (
    MIN_EDGE_COST,
    SearchNode,
)
from search_agent.search.generalised_search.frontier import Frontier
from search_agent.search.generalised_search.link_lookup.contracts import LinkLookup
from search_agent.search.generalised_search.scoring import Scorer, UniformCostScorer

# Estimates compare traversal work, independently of the cost of a game move.
type WorkEstimate = Callable[[Collection[str]], int]


class SearchNodePair(NamedTuple):
    """Pair paths reached from the start and target roots.

    Attributes:
        start: Path node reached from the start root.
        target: Path node reached from the target root. At a meeting, both nodes
            refer to the same word. The initial roots may be different words.
    """

    start: SearchNode
    target: SearchNode

    @property
    def cost(self) -> float:
        """Return the combined cost of both solution lanes."""
        return self.start.cost + self.target.cost


class FrontierPair(NamedTuple):
    """Keep the discovered paths and expansion queues for two search roots.

    Attributes:
        start_frontier: Frontier whose paths begin at the game's start word.
        target_frontier: Frontier rooted at the target word. Its reader determines whether
            paths follow outgoing links or predecessors in the original graph.
    """

    start_frontier: Frontier
    target_frontier: Frontier

    def opposite(self, frontier: Frontier) -> Frontier:
        """Return the frontier rooted at the other endpoint."""
        return (
            self.target_frontier
            if frontier is self.start_frontier
            else self.start_frontier
        )

    def minimum_pending_score(self) -> float:
        """Bound a new meeting when either lane can extend to an already seen word."""
        return min(
            self.start_frontier.minimum_queue_score,
            self.target_frontier.minimum_queue_score,
        )

    def forward_reverse_cost_bound(self) -> float:
        """Bound an undiscovered route for forward/reverse readers of the same graph.

        Shared discovered vertices have already been checked for meetings. An
        undiscovered shorter route must therefore cross at least one further
        edge between the two pending path prefixes. MIN_EDGE_COST supplies that
        edge's lower bound. This requires unrestricted queues and path-cost
        lower-bound scores, as selected by the directed constructors.
        """
        return (
            self.start_frontier.minimum_queue_score
            + self.target_frontier.minimum_queue_score
            + MIN_EDGE_COST
        )


class FrontierSelection(Enum):
    """Choose which nonempty lane expands next.

    START expands only the start_frontier lane, keeping the target_frontier stationary.
    LOWEST_SCORE compares the lanes' best_meeting queued scores, alternating on ties.
    ALTERNATE takes turns while both lanes have work.
    LEAST_WORK compares the configured estimates for their queued words.
    """

    START = auto()
    LOWEST_SCORE = auto()
    ALTERNATE = auto()
    LEAST_WORK = auto()


class GeneralisedShortestPathSearch:
    """Find meetings between two searches using configurable readers and ordering.

    Attributes:
        scorer: Order candidate paths within each lane.
        start_lookup: Reader for the start_frontier lane.
        target_lookup: Reader for the target_frontier lane. Directed search requires
            predecessors in the same graph. Collide requires successors.
        frontier_selection: Rule for choosing the next lane.
        remaining_cost_bound: Bound the cost of any still undiscovered solution
            from the pending queues. See FrontierPair.forward_reverse_cost_bound
            for reverse-graph assumptions. The default minimum also supports
            two outgoing Collide readers.
            Applied only when the scorer declares a suitable bound and queues
            are unrestricted.
        start_work: Estimate of work to expand the start_frontier lane's queued words.
        target_work: Corresponding estimate for the target_frontier lane. Defaults count words.
        stop_when_either_lane_exhausted: For two active lanes, end when one complete
            lane is exhausted. START always follows its own queue. This
            is valid for forward/reverse traversal of the same graph.
        queue_limit: Maximum queued words retained per lane, or None for all.
        batch_size: Maximum words read together, or None for the complete queue.
        max_cost: Exclusive maximum combined cost of a returned meeting.
        max_lane_cost: Exclusive maximum cost of either individual path.
        solution_callback: Called once when the first solution is published.
        max_solutions: Maximum number of strictly improving meetings to publish,
            or None to continue until the queues or resource limits are exhausted.
            The first answer counts as one. Equal-cost and worse meetings are
            discarded, and each expansion batch publishes at most one answer.
            A finite value can stop before the cheapest meeting is proved.


    max_cost bounds the complete route exclusively. max_lane_cost bounds either
    lane independently. Limits count move costs, with each dictionary move costing 1.
    A one-way search keeps the target_frontier as a discovered node and selects only START.
    Use one_way(), collide(), directed() or bidirectional_uniform_cost() for standard configurations.
    """

    @validate_call(config=CALL_VALIDATION)
    def __init__(
        self,
        scorer: Scorer,
        *,
        start_lookup: LinkLookup,
        target_lookup: LinkLookup,
        frontier_selection: FrontierSelection = FrontierSelection.LOWEST_SCORE,
        remaining_cost_bound: Callable[
            [FrontierPair], float
        ] = FrontierPair.minimum_pending_score,
        start_work: WorkEstimate = len,
        target_work: WorkEstimate = len,
        max_solutions: PositiveInt | None = None,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = 8.0,
        max_lane_cost: PositiveFloat = math.inf,
        stop_when_either_lane_exhausted: bool = False,
        solution_callback: Callable[[], None] | None = None,
    ) -> None:
        """Configure traversal directly, checking the assumptions needed by layer scheduling."""
        self.scorer, self.start_lookup, self.target_lookup = (
            scorer,
            start_lookup,
            target_lookup,
        )
        self.queue_limit, self.batch_size = queue_limit, batch_size
        self.max_cost, self.max_lane_cost = max_cost, max_lane_cost
        self.stop_when_either_lane_exhausted = stop_when_either_lane_exhausted
        self.solution_callback = solution_callback
        self.max_solutions = max_solutions
        self.frontier_selection = frontier_selection
        self.remaining_cost_bound = remaining_cost_bound
        self.start_work, self.target_work = start_work, target_work

    @classmethod
    def one_way(
        cls,
        scorer: Scorer,
        *,
        link_lookup: LinkLookup,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = 8.0,
        max_lane_cost: PositiveFloat = math.inf,
        max_solutions: PositiveInt | None = None,
        solution_callback: Callable[[], None] | None = None,
    ) -> GeneralisedShortestPathSearch:
        """Expand only the start_frontier lane, meeting the stationary target_frontier when it is reached.

        The unused target_frontier reader is the same callable. No reverse lookup or
        target_frontier-side scoring is performed. Queue scores declared as lower bounds
        can prune continuations after a cheaper route is found.
        """
        return cls(
            scorer,
            start_lookup=link_lookup,
            target_lookup=link_lookup,
            frontier_selection=FrontierSelection.START,
            queue_limit=queue_limit,
            batch_size=batch_size,
            max_cost=max_cost,
            max_lane_cost=max_lane_cost,
            solution_callback=solution_callback,
            max_solutions=max_solutions,
        )

    @classmethod
    def collide(
        cls,
        scorer: Scorer,
        *,
        link_lookup: LinkLookup,
        alternate_lanes: bool = False,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = 8.0,
        max_lane_cost: PositiveFloat = math.inf,
        max_solutions: PositiveInt | None = None,
        solution_callback: Callable[[], None] | None = None,
    ) -> GeneralisedShortestPathSearch:
        """Follow successors from both roots, retaining cheaper common-word meetings.

        alternate_lanes selects turn-taking rather than comparing queue scores.
        Other limits have the same meaning as the constructor, including a
        exclusive combined max_cost and independent max_lane_cost caps.
        """
        selection = (
            FrontierSelection.ALTERNATE
            if alternate_lanes
            else FrontierSelection.LOWEST_SCORE
        )
        return cls(
            scorer,
            start_lookup=link_lookup,
            target_lookup=link_lookup,
            frontier_selection=selection,
            queue_limit=queue_limit,
            batch_size=batch_size,
            max_cost=max_cost,
            max_lane_cost=max_lane_cost,
            solution_callback=solution_callback,
            max_solutions=max_solutions,
        )

    @classmethod
    def directed(
        cls,
        scorer: Scorer,
        outgoing_links: LinkLookup,
        incoming_links: LinkLookup,
        *,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = 8.0,
        max_lane_cost: PositiveFloat = math.inf,
        max_solutions: PositiveInt | None = None,
        solution_callback: Callable[[], None] | None = None,
    ) -> GeneralisedShortestPathSearch:
        """Follow successors and predecessors, using score ordering and retaining improvements.

        Both readers must describe the same graph and legal-link rules. A scorer
        can guide either lane's ordering. Queue scores are not used as bounds on
        a complete route, so correctness does not assume an admissible heuristic.
        """
        return cls(
            scorer,
            stop_when_either_lane_exhausted=True,
            remaining_cost_bound=FrontierPair.forward_reverse_cost_bound,
            start_lookup=outgoing_links,
            target_lookup=incoming_links,
            queue_limit=queue_limit,
            batch_size=batch_size,
            max_cost=max_cost,
            max_lane_cost=max_lane_cost,
            solution_callback=solution_callback,
            max_solutions=max_solutions,
        )

    @classmethod
    def bidirectional_uniform_cost(
        cls,
        outgoing_links: LinkLookup,
        incoming_links: LinkLookup,
        *,
        outgoing_work: WorkEstimate = len,
        incoming_work: WorkEstimate = len,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = math.inf,
        max_lane_cost: PositiveFloat = math.inf,
        max_solutions: PositiveInt | None = None,
        solution_callback: Callable[[], None] | None = None,
    ) -> GeneralisedShortestPathSearch:
        """Configure forward/reverse uniform-cost search with automatic cost-bound pruning.

        The default work estimates count queued words. Pass array readers'
        estimate_work methods to compare stored relations instead. batch_size
        limits each read, with None reading the complete queued frontier.
        UniformCostScorer orders by accumulated cost and supports weighted edges.
        Search retains improvements until its bounds rule out cheaper continuations.
        """
        return cls(
            UniformCostScorer(),
            stop_when_either_lane_exhausted=True,
            remaining_cost_bound=FrontierPair.forward_reverse_cost_bound,
            start_lookup=outgoing_links,
            target_lookup=incoming_links,
            frontier_selection=FrontierSelection.LEAST_WORK,
            start_work=outgoing_work,
            target_work=incoming_work,
            batch_size=batch_size,
            max_cost=max_cost,
            max_lane_cost=max_lane_cost,
            solution_callback=solution_callback,
            max_solutions=max_solutions,
        )

    async def _run_search(
        self,
        solutions: AsyncGenerator[SearchNodePair],
        timeout_seconds: float = math.inf,
    ) -> SearchNodePair | None:
        """Consume improving solutions under one traversal timeout.

        Args:
            solutions: Traversal that yields its first route and each cheaper
                replacement before awaiting more work. Its own loop limits
                expansions and yields control so asyncio can deliver cancellation.
            timeout_seconds: Maximum traversal duration in seconds. Infinity
                schedules no timer. Public search methods validate this value.

        Returns:
            Last yielded solution, or None if none was found before traversal
            finished, used its expansion allowance, or reached its own timeout.

        The solution observer is called once, when the first solution arrives.
        The generator is closed before returning or propagating an error.
        Caller cancellation and lookup failures, including their TimeoutError,
        propagate normally.
        """
        # Retain results outside traversal so interrupting its next await cannot lose them.
        best_solution: SearchNodePair | None = None
        solution_count = 0
        timer = asyncio.timeout(
            None if math.isinf(timeout_seconds) else timeout_seconds
        )

        # Close suspended traversal on every exit. Suppress only the limits owned here.
        async with aclosing(solutions):
            try:
                async with timer:
                    async for solution in solutions:
                        # Notify once for first-solution measurements, independent of route type.
                        if best_solution is None and self.solution_callback is not None:
                            self.solution_callback()
                        best_solution = solution
                        # The generator publishes its first answer and cheaper replacements.
                        # Counting equal or worse meetings would not measure useful answers.
                        solution_count += 1
                        if (
                            self.max_solutions is not None
                            and solution_count >= self.max_solutions
                        ):
                            break
            except TimeoutError:
                # Check that the error was raised by the local timer here and not something else
                if not timer.expired():
                    raise

        return best_solution

    @property
    def options_display(self) -> list[str]:
        """Return configured frontier and scorer options."""
        return [
            f"FrontierSelection: {self.frontier_selection.name.lower()}",
            f"MaxLaneCost: {self.max_lane_cost:g}",
            f"MaxSolutions: {self.max_solutions}",
            f"QueueLimit: {self.queue_limit}",
            f"BatchSize: {self.batch_size}",
            f"MaxCost: {self.max_cost:g}",
            f"Scorer: {self.scorer}",
        ]

    def __repr__(self) -> str:
        """Return the search class name and configured options."""
        return f"{self.__class__.__name__} ({', '.join(self.options_display)})"

    @property
    def _preserves_route_prefixes(self) -> bool:
        """Whether queue/cost limits retain every prefix of a route below max_cost.

        A stricter per-lane cap can leave valid meetings that the opposite side
        must still discover, even after this side has exhausted its own queue.
        """
        return self.queue_limit is None and self.max_lane_cost >= self.max_cost

    def _select_frontier(
        self, frontiers: FrontierPair, previous: Frontier
    ) -> Frontier | None:
        """Apply the configured lane selection to nonempty queues."""
        # Directed search needs both sides to remain reachable. Collide can keep
        # finding meetings against the completed side's already discovered words.
        if self.frontier_selection is FrontierSelection.START:
            return frontiers.start_frontier if frontiers.start_frontier else None

        available = [frontier for frontier in frontiers if frontier]
        directed_lane_exhausted = (
            self.stop_when_either_lane_exhausted
            and self._preserves_route_prefixes
            and len(available) < 2
        )

        if not available or directed_lane_exhausted:
            return None
        if len(available) == 1:
            return available[0]

        # Lane selection is independent of node scoring within the chosen lane.
        match self.frontier_selection:
            case FrontierSelection.ALTERNATE:
                return frontiers.opposite(previous)

            case FrontierSelection.LEAST_WORK:
                start_work = self.start_work(frontiers.start_frontier.queued_words)
                target_work = self.target_work(frontiers.target_frontier.queued_words)
                return (
                    frontiers.target_frontier
                    if target_work < start_work
                    else frontiers.start_frontier
                )

            case FrontierSelection.LOWEST_SCORE:
                if (
                    frontiers.start_frontier.minimum_queue_score
                    == frontiers.target_frontier.minimum_queue_score
                ):
                    return frontiers.opposite(previous)
                return min(available, key=lambda frontier: frontier.minimum_queue_score)

    async def _prepare_frontiers(
        self, roots: SearchNodePair, rules: EdgeConstraints
    ) -> FrontierPair:
        """Construct live views first, then attach scorers for active frontiers only."""
        frontiers = FrontierPair(
            Frontier(roots.start.word, self.start_lookup.bind_constraints(rules)),
            Frontier(roots.target.word, self.target_lookup.bind_constraints(rules)),
        )
        frontiers.start_frontier.attach_scorer(
            await self.scorer.bind_frontiers(
                frontiers.start_frontier, frontiers.target_frontier
            )
        )
        if self.frontier_selection is not FrontierSelection.START:
            frontiers.target_frontier.attach_scorer(
                await self.scorer.bind_frontiers(
                    frontiers.target_frontier, frontiers.start_frontier
                )
            )
        return frontiers

    def _can_use_global_bound(self, frontiers: FrontierPair) -> bool:
        """Require every active priority to bound the quantity used by stopping."""
        start = frontiers.start_frontier.scorer
        if self.frontier_selection is FrontierSelection.START:
            return (
                start.is_upper_bounded_by_current_cost
                or start.is_lower_bound_on_total_cost
            )
        return (
            start.is_upper_bounded_by_current_cost
            and frontiers.target_frontier.scorer.is_upper_bounded_by_current_cost
        )

    async def _meeting_solutions(
        self, frontiers: FrontierPair, max_expansions: int = 1000
    ) -> AsyncGenerator[SearchNodePair]:
        """Publish cheaper meetings before suspending to score their continuations.

        Admission retains boundary meetings, while the stricter continuation
        limit avoids expanding paths that cannot add another permitted move.
        Every requested source consumes one shared expansion allowance.
        """
        single_direction = self.frontier_selection is FrontierSelection.START
        terminal_words: frozenset[LookupWord] = (
            frozenset({frontiers.target_frontier.root_word})
            if single_direction
            else frozenset()
        )
        best_meeting: SearchNodePair | None = None
        previous = frontiers.target_frontier
        remaining = max_expansions

        # All active roots exist before the first score call observes either view.
        solution_limit = self.max_cost
        admission_limit = min(solution_limit, self.max_lane_cost)
        continuation_limit = admission_limit - MIN_EDGE_COST
        fixed_target_limit = solution_limit if single_direction else None
        active = (frontiers.start_frontier,) if single_direction else tuple(frontiers)
        for frontier in active:
            await frontier.enqueue(
                (frontier.best_by_word[frontier.root_word],),
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=fixed_target_limit,
                terminal_words=terminal_words,
            )

        while (
            remaining > 0
            and (frontier := self._select_frontier(frontiers, previous)) is not None
        ):
            # Yield cooperatively even with an in-memory reader and synchronous model.
            await asyncio.sleep(0)
            if (
                best_meeting is not None
                and self._preserves_route_prefixes
                and self._can_use_global_bound(frontiers)
            ):
                pending_bound = (
                    frontiers.start_frontier.minimum_queue_score
                    if single_direction
                    else self.remaining_cost_bound(frontiers)
                )
                if pending_bound >= best_meeting.cost:
                    return

            # The algorithm alone translates complete-solution caps into path limits.
            solution_limit = min(
                self.max_cost, best_meeting.cost if best_meeting else math.inf
            )
            admission_limit = min(solution_limit, self.max_lane_cost)
            continuation_limit = admission_limit - MIN_EDGE_COST
            fixed_target_limit = solution_limit if single_direction else None
            expansion = await frontier.expand_batch(
                min(self.batch_size or remaining, remaining),
                admission_cost_limit=admission_limit,
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=fixed_target_limit,
            )
            remaining -= expansion.expanded_count
            previous = frontier

            # Check every admitted child, including children that cannot be expanded.
            improved = False
            for node in expansion.admitted_nodes:
                other = frontiers.opposite(frontier).best_by_word.get(node.word)
                if other is None:
                    continue
                meeting = (
                    SearchNodePair(node, other)
                    if frontier is frontiers.start_frontier
                    else SearchNodePair(other, node)
                )
                if meeting.cost < solution_limit:
                    best_meeting, solution_limit, improved = meeting, meeting.cost, True

            # Publishing before scoring preserves this incumbent if the next await expires.
            if improved:
                assert best_meeting is not None
                yield best_meeting
            continuation_limit = min(solution_limit, self.max_lane_cost) - MIN_EDGE_COST
            fixed_target_limit = solution_limit if single_direction else None
            await frontier.enqueue(
                expansion.admitted_nodes,
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=fixed_target_limit,
                terminal_words=terminal_words,
            )
            frontier.trim_queue(
                self.queue_limit,
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=fixed_target_limit,
            )

    async def _search_meeting(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints,
        max_expansions: int,
        timeout_seconds: float,
    ) -> SearchNodePair | None:
        """Prepare providers outside the traversal timeout and run the shared engine."""
        if start == target:
            node = SearchNode(start, 0.0, 0)
            return SearchNodePair(node, node)
        if max_expansions == 0 or timeout_seconds == 0:
            return None

        # Binding uses injected resources; the generalized algorithm opens no sessions.
        roots = SearchNodePair(SearchNode(start, 0.0, 0), SearchNode(target, 0.0, 0))
        frontiers = await self._prepare_frontiers(roots, edge_constraints)
        return await self._run_search(
            self._meeting_solutions(frontiers, max_expansions), timeout_seconds
        )

    @validate_call(config=CALL_VALIDATION)
    async def search(
        self,
        start: LookupWord,
        target: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
        max_expansions: NonNegativeInt = 1000,
        *,
        timeout_seconds: NonNegativeFloat = math.inf,
    ) -> MeetingResult | None:
        """Return neutral meeting paths in the directions supplied by the caller.

        Words are normalized by LookupWord. max_expansions counts neighbour reads
        across both lanes. timeout_seconds is cooperative. None means no answer
        was found within these limits, rather than a proof of unreachability.
        The traversal timeout starts after reader and scorer preparation.
        """
        meeting = await self._search_meeting(
            start, target, edge_constraints, max_expansions, timeout_seconds
        )
        return (
            MeetingResult(
                start_path=meeting.start.path,
                target_path=meeting.target.path,
                cost=meeting.cost,
            )
            if meeting is not None
            else None
        )
