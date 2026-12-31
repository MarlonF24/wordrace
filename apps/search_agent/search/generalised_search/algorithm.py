"""Find a route by growing paths until they reach a common word.

Each side of the search has a reader that lists possible steps and a
scorer that ranks the paths worth trying next. We check for a meeting
as soon as we find a path to a word the other side has reached. The
first meeting can take more moves than a later one, so keep the cheapest
answer found before time or the allowed number of expansions runs out.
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
from dataclasses import dataclass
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

from .contracts import (
    MIN_EDGE_COST,
    SearchNode,
)
from .frontier import Frontier
from .link_lookup.contracts import LinkLookup
from .scoring import Scorer, UniformCostScorer

# Estimates compare traversal work, independently of the cost of a game move.
type FrontierWorkEstimate = Callable[[Collection[str]], int]
"""Estimate expansion work for queued words; both frontier callbacks must use the same units."""


@dataclass
class SearchProgress:
    """Keep the stopping reason with one request while its two sides take turns.

    Unless the search records another reason, it used its expansion allowance
    or stopped without enough evidence to prove an answer."""

    reason: str = "expansion_limit"


class SearchNodePair(NamedTuple):
    """Pair paths reached from the start and target roots."""

    start: SearchNode
    """Path node reached from the start root."""
    target: SearchNode
    """Path node reached from the target root. At a meeting, both nodes
    refer to the same word. The initial roots may be different words."""

    @property
    def cost(self) -> float:
        """Return the combined cost of both solution lanes."""
        return self.start.cost + self.target.cost


class FrontierPair(NamedTuple):
    """Keep the discovered paths and expansion queues for two search roots."""

    start_frontier: Frontier
    """Frontier whose paths begin at the game's start word."""
    target_frontier: Frontier
    """Frontier rooted at the target word. Its reader determines whether
    paths follow outgoing links or predecessors in the original graph."""

    def opposite(self, frontier: Frontier) -> Frontier:
        """Return the frontier rooted at the other endpoint."""
        return (
            self.target_frontier
            if frontier is self.start_frontier
            else self.start_frontier
        )


class FrontierSelection(Enum):
    """Choose which frontier may expand and how to select its next turn.

    A lane is a path grown from one of the two roots. START keeps the target
    stationary. The other policies allow both lanes to grow.
    """

    START = auto()
    """Expand the start frontier while retaining the target root for meetings."""
    LOWEST_SCORE = auto()
    """Choose the smaller queued priority; alternate when the priorities tie."""
    ALTERNATE = auto()
    """Take turns while both frontiers still have queued words."""
    LEAST_WORK = auto()
    """Choose the frontier with less estimated work across its queued words."""

    def active_frontiers(self, frontiers: FrontierPair) -> tuple[Frontier, ...]:
        """Return the frontiers this policy permits to expand during the search."""
        return (
            (frontiers.start_frontier,)
            if self is FrontierSelection.START
            else tuple(frontiers)
        )


class GeneralisedShortestPathSearch:
    """Grow paths from two roots and report each cheaper shared-word meeting.

    Each frontier records the cheapest path it has discovered to each word.
    The selection policy chooses a frontier, its reader supplies neighbors,
    and its scorer orders the resulting paths. A solution joins paths that
    reach the same word. The readers determine how those paths can be used:
    outgoing/incoming finds regular routes; outgoing/outgoing finds Collide
    meetings. Both readers must use the same graph and edge costs.

    Scores can always guide ordering. They prune work only when their declared
    guarantees and the two readers' rules justify a cost bound. Trimming a queue
    can discard useful paths, so a finite queue limit sacrifices completeness.
    Resource limits and stopping after a fixed number of solutions can also
    leave a cheaper route undiscovered.

    Use one_way(), collide(), directed(), or bidirectional_uniform_cost() for
    common configurations. All use the same traversal loop.
    """

    @validate_call(config=CALL_VALIDATION)
    def __init__(
        self,
        scorer: Scorer,
        *,
        start_lookup: LinkLookup,
        target_lookup: LinkLookup,
        frontier_selection: FrontierSelection = FrontierSelection.LOWEST_SCORE,
        start_work: FrontierWorkEstimate = len,
        target_work: FrontierWorkEstimate = len,
        max_solutions: PositiveInt | None = None,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = 8.0,
        max_lane_cost: PositiveFloat = math.inf,
        solution_callback: Callable[[], None] | None = None,
    ) -> None:
        """Configure readers, ordering, and limits without preparing a search.

        Args:
            scorer: Factory bound separately to each active frontier.
            start_lookup: Reader for paths from the start root.
            target_lookup: Reader for paths from the target root. It must use
                the same graph and edge costs as start_lookup.
            frontier_selection: Which frontiers can expand and how turns are chosen.
            start_work: Estimate the work of reading the start queue. Used only
                by LEAST_WORK. The default counts queued words; an array reader's
                estimate_work counts stored links. Both callbacks must use the
                same units. These estimates affect scheduling, never route cost.
            target_work: Corresponding estimate for the target queue.
            max_solutions: Stop after this many strictly improving answers,
                including the first answer. None allows further improvements.
            queue_limit: Keep at most this many queued words per frontier.
                None keeps every eligible word.
            batch_size: Maximum words read per turn. None reads the whole chosen
                queue, subject to the remaining expansion allowance.
            max_cost: Exclusive limit on the combined cost of both meeting paths.
            max_lane_cost: Exclusive limit on each path independently.
            solution_callback: Called once when the first solution is published.
        """
        self.scorer = scorer
        """Factory that prepares priorities and guarantees for each active frontier."""
        self.start_lookup = start_lookup
        """Provider of legal steps from the start root."""
        self.target_lookup = target_lookup
        """Provider of legal steps from the target root, using the same graph."""
        self.frontier_selection = frontier_selection
        """Policy that chooses which frontier expands next."""
        self.start_work = start_work
        """Estimate the start queue's expansion work for LEAST_WORK scheduling."""
        self.target_work = target_work
        """Estimate the target queue's expansion work in the same units as start_work."""
        self.queue_limit = queue_limit
        """Maximum queued words per frontier; None retains all eligible words."""
        self.batch_size = batch_size
        """Maximum words read per turn; None permits the whole chosen queue."""
        self.max_cost = max_cost
        """Exclusive limit on the sum of the two meeting-path costs."""
        self.max_lane_cost = max_lane_cost
        """Exclusive limit on either individual meeting-path cost."""
        self.solution_callback = solution_callback
        """Observer called when the first solution is published, if supplied."""
        self.max_solutions = max_solutions
        """Maximum strictly improving answers, or None to continue searching."""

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
        """Follow links from the start until a path reaches the target.

        Args:
            scorer: Decide which paths from the start to try first.
            link_lookup: Read possible clicks from each word.
            queue_limit: Maximum pending words per side. By default keep all
                candidates. Dropping a word can hide a shorter route.
            batch_size: Read links for up to this many words per turn. None
                uses the whole queue within the remaining expansion allowance.
            max_cost: The total cost must be strictly less than this limit.
            max_lane_cost: Each side's cost must also be below this limit.
            max_solutions: Stop after this many improving routes, counting the
                first. By default keep looking for a cheaper route.
            solution_callback: If supplied, call once when the first route is found.

        Returns:
            A search that keeps the target fixed. It never needs a list of the
            words that link to the target.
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
        """Follow outgoing links from either end until both paths share a word.

        Args:
            scorer: Decide which paths to try first on each side.
            link_lookup: Read possible clicks from either side.
            alternate_lanes: Take turns when both sides have work. By default
                try the side whose next path has the lower score.
            queue_limit: Maximum pending words per side. By default keep all
                candidates. Dropping a word can hide a shorter route.
            batch_size: Read links for up to this many words per turn. None
                uses the whole queue within the remaining expansion allowance.
            max_cost: The total cost must be strictly less than this limit.
            max_lane_cost: Each side's cost must also be below this limit.
            max_solutions: Stop after this many improving routes, counting the
                first. By default keep looking for a cheaper route.
            solution_callback: If supplied, call once when the first route is found.

        Returns:
            A search for a word reachable from both sides. A meeting can occur
            at either starting word, with no moves on that side.
        """
        # In Collide the target side follows the same outgoing links as the start.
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
        """Follow clicks from the start and look for possible previous words from the target.

        Args:
            scorer: Order paths on each side. Search can skip paths only if
                the scorer gives a reliable lower bound on their remaining cost.
            outgoing_links: Read words reached by a click.
            incoming_links: Read words a player could have clicked from, using
                the same dictionary and costs as outgoing_links.
            queue_limit: Maximum pending words per side. By default keep all
                candidates. Dropping a word can hide a shorter route.
            batch_size: Read links for up to this many words per turn. None
                uses the whole queue within the remaining expansion allowance.
            max_cost: The total cost must be strictly less than this limit.
            max_lane_cost: Each side's cost must also be below this limit.
            max_solutions: Stop after this many improving routes, counting the
                first. By default keep looking for a cheaper route.
            solution_callback: If supplied, call once when the first route is found.

        Returns:
            A search that can work backward from the target. For example, if
            dog links to pet, the target side can step from pet back to dog.
        """
        return cls(
            scorer,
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
        outgoing_work: FrontierWorkEstimate = len,
        incoming_work: FrontierWorkEstimate = len,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = math.inf,
        max_lane_cost: PositiveFloat = math.inf,
        max_solutions: PositiveInt | None = None,
        solution_callback: Callable[[], None] | None = None,
    ) -> GeneralisedShortestPathSearch:
        """Explore the cheapest paths first on each side of a regular search.

        Args:
            outgoing_links: Read possible clicks from the start side.
            incoming_links: Trace the same dictionary links backward from the target.
            outgoing_work: Estimate the work of reading the start side's queue.
                The default counts queued words. An array reader can instead
                count the links stored for those words.
            incoming_work: Estimate work on the target side in the same units.
            batch_size: Read links for up to this many words per turn. None
                uses the whole queue within the remaining expansion allowance.
            max_cost: The total cost must be strictly less than this limit.
            max_lane_cost: Each side's cost must also be below this limit.
            max_solutions: Stop after this many improving routes, counting the
                first. By default keep looking for a cheaper route.
            solution_callback: If supplied, call once when the first route is found.

        Returns:
            A search that expands the side with less estimated work first.
            Within each side, cheaper paths go first. The work estimates
            never change how much a move costs.
        """
        return cls(
            UniformCostScorer(),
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
        timeout_seconds: float,
        progress: SearchProgress,
    ) -> SearchNodePair | None:
        """Consume improving solutions under one traversal timeout.

        Args:
            solutions: Traversal that yields its first route and each cheaper
                replacement before awaiting more work. Its own loop limits
                expansions and yields control so asyncio can deliver cancellation.
            timeout_seconds: Maximum traversal duration in seconds. Infinity
                schedules no timer. Public search methods validate this value.
            progress: Record a timeout or solution limit here so the caller can
                tell why we stopped even when the generator yielded nothing.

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
                            progress.reason = "solution_limit"
                            break
            except TimeoutError:
                # Provider timeouts must reach the caller; only our own deadline ends traversal.
                if not timer.expired():
                    raise
                progress.reason = "timeout"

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
        """Choose which side should read links next.

        Args:
            frontiers: Words queued on each side, including any stationary side.
            previous: Last side to take a turn, used when alternating or breaking
                a tie between equal scores.

        Returns:
            A side allowed to move that has work left, or None if both are done.
        """
        # A stationary target in a one-way search never takes a turn.
        available = [
            frontier
            for frontier in self.frontier_selection.active_frontiers(frontiers)
            if frontier
        ]
        if not available:
            return None
        if len(available) == 1:
            return available[0]

        # Lane selection is independent of node scoring within the chosen lane.
        if self.frontier_selection is FrontierSelection.ALTERNATE:
            return frontiers.opposite(previous)
        if self.frontier_selection is FrontierSelection.LEAST_WORK:
            start_work = self.start_work(frontiers.start_frontier.queued_words)
            target_work = self.target_work(frontiers.target_frontier.queued_words)
            return (
                frontiers.target_frontier
                if target_work < start_work
                else frontiers.start_frontier
            )

        # Equal priorities alternate so neither frontier monopolizes equal-score work.
        if (
            frontiers.start_frontier.minimum_queue_score
            == frontiers.target_frontier.minimum_queue_score
        ):
            return frontiers.opposite(previous)
        return min(available, key=lambda frontier: frontier.minimum_queue_score)

    async def _prepare_frontiers(
        self, roots: SearchNodePair, rules: EdgeConstraints
    ) -> FrontierPair:
        """Prepare both sides of a search before starting the timer.

        Args:
            roots: The two words where the paths begin.
            rules: Which links each reader may follow, in its own direction.

        Returns:
            A pair of queues with a scorer for each side allowed to move.
        """
        frontiers = FrontierPair(
            Frontier(roots.start.word, self.start_lookup.bind_constraints(rules)),
            Frontier(roots.target.word, self.target_lookup.bind_constraints(rules)),
        )

        # A scorer can inspect paths on the opposite side, so both sides must exist first.
        for frontier in self.frontier_selection.active_frontiers(frontiers):
            frontier.attach_scorer(
                await self.scorer.bind_frontiers(frontier, frontiers.opposite(frontier))
            )
        return frontiers

    def _remaining_cost_bound(
        self,
        active: tuple[Frontier, ...],
        fixed_target_frontiers: frozenset[Frontier],
    ) -> float:
        """Bound the cost of any solution still requiring expansion.

        Args:
            active: Sides allowed to read links, including any whose queue is empty.
            fixed_target_frontiers: Sides for which reaching the opposite starting
                word represents a complete route.

        Returns:
            A lower bound on the cost of any undiscovered solution, or negative
            infinity if the queue scores give no useful guarantee.

        A fixed-root score bounds the whole solution when this reader can reverse
        the other lane. A stationary opposite root also satisfies that condition.
        Each qualifying frontier supplies its own complete-solution bound; use
        the largest of them, since adding them would count the route twice.

        A scorer declaring is_upper_bounded_by_current_cost supplies priorities
        no greater than the cost already spent. The minimum across all active
        queues therefore bounds the cost of a new meeting in any traversal.
        When each reader permits exactly the reversed steps of the other, an
        undiscovered route must cross another edge between pending path prefixes.
        Every shared discovered word has already been checked for a meeting.
        The sum of the two scores plus MIN_EDGE_COST is then a stronger bound.

        The caller must retain all route prefixes before using these queue-wide
        bounds. A beam or a restrictive per-lane limit breaks that assumption.
        """
        bounds = [
            frontier.minimum_queue_score
            for frontier in fixed_target_frontiers
            if frontier.scorer.is_lower_bound_on_total_cost
            or frontier.scorer.is_upper_bounded_by_current_cost
        ]

        # Any undiscovered meeting needs at least one further path expansion.
        if all(frontier.scorer.is_upper_bounded_by_current_cost for frontier in active):
            bounds.append(min(frontier.minimum_queue_score for frontier in active))

            # Mutual reversal lets the two pending prefixes bound one connecting route.
            if len(active) == 2 and len(fixed_target_frontiers) == 2:
                bounds.append(
                    sum(frontier.minimum_queue_score for frontier in active)
                    + MIN_EDGE_COST
                    if all(active)
                    else math.inf
                )
        return max(bounds, default=-math.inf)

    async def _meeting_solutions(
        self,
        frontiers: FrontierPair,
        max_expansions: int,
        progress: SearchProgress,
    ) -> AsyncGenerator[SearchNodePair]:
        """Report each better route as soon as both sides reach the same word.

        Args:
            frontiers: Paths discovered so far from each starting word. Searching
                updates both sides in place.
            max_expansions: How many words we may read links for across both
                sides. A word with no links still counts.
            progress: Record when no remaining path could improve the answer
                or when the search has run out of paths to try.

        Yields:
            The first pair of paths that meet, then each cheaper pair. Yield
            before scoring the next batch so a timeout cannot lose this route.

        The admission limit keeps paths that can complete a meeting. Expansion
        needs a stricter limit because another step costs at least MIN_EDGE_COST.
        For example, with exclusive max_cost=8 and unit edges, a path costing 7
        can finish a meeting but cannot usefully take another step.

        A queued word keeps its score until a cheaper path to it arrives.
        """
        active = self.frontier_selection.active_frontiers(frontiers)

        # Reversing the other lane turns a meeting into a route to its root.
        # When that lane is stationary, the meeting itself must be at its root.
        fixed_target_frontiers = frozenset(
            frontier
            for frontier in active
            if frontiers.opposite(frontier) not in active
            or frontier.constraints.permits_reverse_of(
                frontiers.opposite(frontier).constraints
            )
        )
        best_meeting: SearchNodePair | None = None
        previous = frontiers.target_frontier
        remaining = max_expansions

        # Leave room for another step when queueing work. Retain all roots for meetings.
        solution_limit = self.max_cost
        admission_limit = min(solution_limit, self.max_lane_cost)
        continuation_limit = admission_limit - MIN_EDGE_COST
        for frontier in active:
            await frontier.enqueue(
                (frontier.best_by_word[frontier.root_word],),
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=(
                    solution_limit if frontier in fixed_target_frontiers else None
                ),
            )

        while (
            remaining > 0
            and (frontier := self._select_frontier(frontiers, previous)) is not None
        ):
            # Yield cooperatively even with an in-memory reader and synchronous model.
            await asyncio.sleep(0)
            if best_meeting is not None and self._preserves_route_prefixes:
                pending_bound = self._remaining_cost_bound(
                    active, fixed_target_frontiers
                )
                if pending_bound >= best_meeting.cost:
                    progress.reason = "proved"
                    return

            # A better meeting tightens both path limits, since costs are nonnegative.
            admission_limit = min(solution_limit, self.max_lane_cost)
            continuation_limit = admission_limit - MIN_EDGE_COST
            expansion = await frontier.expand_batch(
                min(self.batch_size or remaining, remaining),
                admission_cost_limit=admission_limit,
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=(
                    solution_limit if frontier in fixed_target_frontiers else None
                ),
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
            await frontier.enqueue(
                expansion.admitted_nodes,
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=(
                    solution_limit if frontier in fixed_target_frontiers else None
                ),
            )
            frontier.trim_queue(
                self.queue_limit,
                continuation_cost_limit=continuation_limit,
                fixed_target_score_limit=(
                    solution_limit if frontier in fixed_target_frontiers else None
                ),
            )

        # Empty queues prove completion only when useful prefixes were retained.
        if (
            self._select_frontier(frontiers, previous) is None
            and self._preserves_route_prefixes
            and math.isinf(self.max_cost)
        ):
            progress.reason = "exhausted"

    async def _search_meeting(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints,
        max_expansions: int,
        timeout_seconds: float,
        progress: SearchProgress,
    ) -> SearchNodePair | None:
        """Find the best pair of paths within the caller's limits.

        Args:
            start: Lowercase word for the first side.
            target: Lowercase word for the second side, fixed in a one-way search.
            edge_constraints: Which dictionary links both sides may follow.
            max_expansions: Total words whose links we may read.
            timeout_seconds: Seconds to search after preparing both sides.
            progress: Where to record why the search stopped.

        Returns:
            The two paths as linked nodes, or None if no meeting was found.
        """
        # Equal words need no clicks, even if the caller allows no work.
        if start == target:
            progress.reason = "proved"
            node = SearchNode(start, 0.0, 0)
            return SearchNodePair(node, node)

        # Skip preparing readers and scorers when we cannot use them.
        if max_expansions == 0:
            return None
        if timeout_seconds == 0:
            progress.reason = "timeout"
            return None

        # Prepare both sides before starting the timer in _run_search.
        roots = SearchNodePair(SearchNode(start, 0.0, 0), SearchNode(target, 0.0, 0))
        frontiers = await self._prepare_frontiers(roots, edge_constraints)
        return await self._run_search(
            self._meeting_solutions(frontiers, max_expansions, progress),
            timeout_seconds,
            progress,
        )

    async def search(
        self,
        start: LookupWord,
        target: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
        max_expansions: NonNegativeInt = 1000,
        *,
        timeout_seconds: NonNegativeFloat = math.inf,
    ) -> MeetingResult | None:
        """Find the cheapest meeting we can within the search limits.

        Args:
            start: First word. Both words are lowercased before search.
            target: Fixed destination or the other starting word in Collide.
            edge_constraints: By default follow lemmas in all fields and allow
                every part of speech.
            max_expansions: Read links for up to this many words across both sides.
            timeout_seconds: Seconds to search after setup. By default there is
                no deadline. Work between time checks can run past the limit.

        Returns:
            Paths from both words to the meeting, or None if none was found.
            Use regular_result() to join a backward path to the forward one,
            or collide_result() to keep two forward paths. Either limit can
            hide a better route. Use assess() to find out why search stopped.
        """
        # Let assess validate the inputs and interpret the meeting for both callers.
        result, _ = await self.assess(
            start,
            target,
            edge_constraints,
            max_expansions,
            timeout_seconds=timeout_seconds,
        )
        return result

    @validate_call(config=CALL_VALIDATION)
    async def assess(
        self,
        start: LookupWord,
        target: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
        max_expansions: NonNegativeInt = 1000,
        *,
        timeout_seconds: NonNegativeFloat = math.inf,
    ) -> tuple[MeetingResult | None, str]:
        """Find a meeting and report why search stopped.

        Args:
            start: First word. Both words are lowercased before comparison.
            target: Fixed destination or the second starting word in Collide.
            edge_constraints: Which links to allow. By default follow lemmas
                across all fields and parts of speech.
            max_expansions: Words whose links we may read across both sides.
                A word with no links still counts.
            timeout_seconds: Seconds allowed after setup, unlimited by default.
                Identical words need no work, even with either limit set to zero.

        Returns:
            The best meeting found (None if absent) and a stopping reason.
            A timeout or work limit can leave a shorter route undiscovered.
            The API uses proved and exhausted to recognize completed searches.
        """
        # Keep traversal evidence local so concurrent searches cannot overwrite it.
        progress = SearchProgress()
        meeting = await self._search_meeting(
            start, target, edge_constraints, max_expansions, timeout_seconds, progress
        )

        # Return the words on each path without exposing the internal search nodes.
        if meeting is None:
            return None, progress.reason
        result = MeetingResult(
            start_path=meeting.start.path,
            target_path=meeting.target.path,
            cost=meeting.cost,
        )
        return result, progress.reason
