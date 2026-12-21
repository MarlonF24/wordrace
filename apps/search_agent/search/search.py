"""Constrained traversal with injectable readers for dictionary graph neighbours.

Traversal generators yield solutions whenever a cheaper route is discovered.
The shared runner owns their execution limits and retains the latest solution
when its expansion allowance or timeout ends.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Sequence,
)
from contextlib import aclosing
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial
from typing import NamedTuple, Protocol, runtime_checkable

from pqdict import pqdict
from pydantic import (
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    validate_call,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import ASYNC_SESSION_MAKER, Dictionary
from search_agent.search.contracts import (
    DEFAULT_EDGE_CONSTRAINTS,
    EdgeConstraints,
    LookupWord,
    MeetingResult,
)
from search_agent.search.scoring import (
    Scorer,
    SearchNode,
    TargetBoundScorer,
    UniformCostScorer,
)

MIN_EDGE_COST = 1.0


# Validate public inputs once. Lookup and scorer objects keep their existing Python interfaces.
CALL_VALIDATION = ConfigDict(arbitrary_types_allowed=True, strict=True)


class SearchEdge(NamedTuple):
    """Represent one step in the reader's traversal direction.

    Attributes:
        target: Neighbour reached in the configured traversal direction. Incoming
            readers return a predecessor in the original directed graph.
        cost: Finite transition cost no smaller than ``MIN_EDGE_COST``. Link
            readers must uphold this contract.
    """

    target: str
    cost: float = MIN_EDGE_COST


type LinkBatch = dict[str, tuple[SearchEdge, ...]]
type LinkReader = Callable[
    [Sequence[str]],
    Awaitable[LinkBatch],
]


@runtime_checkable
class LinkLookup(Protocol):
    """Read neighbours in one configured direction under the request's legal-link rules."""

    async def __call__(
        self,
        source_words: Collection[str],
        /,
        *,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> LinkBatch:
        """Read normalized LookupWord keys, preserving the SearchEdge cost contract."""
        ...


# Estimates compare traversal work, independently of the cost of a game move.
type WorkEstimate = Callable[[Collection[str]], int]


async def get_links(
    source_words: Collection[str],
    session: AsyncSession,
    edge_constraints: EdgeConstraints,
) -> LinkBatch:
    """Read allowed dictionary links for a group of words.

    Args:
        source_words: Lowercase keys already normalized at the search boundary
            according to LookupWord. Their order does not affect the returned mapping.
        session: Database session used for the dictionary query.
        edge_constraints: Whether to use word forms or base forms, which
            dictionary sections to include, and which parts of speech to allow.

    Returns:
        Found source words mapped to sorted, lowercase target words. Repeated
        targets appear once, and each target represents one move. Words with no
        dictionary row are omitted.
    """
    if not source_words:
        return {}

    db_result = await session.execute(
        select(Dictionary.word, Dictionary.all_links).where(
            Dictionary.word.in_(source_words)
        )
    )
    links_by_word: LinkBatch = {}

    # Extract each source independently while the database query remains batched.
    for source_word, all_links in db_result.tuples():
        target_words: set[str] = set()
        lexical_fields: dict[str, dict[str, tuple[str, ...]]] = (all_links or {}).get(
            edge_constraints.link_field, {}
        )
        for lexical_field in edge_constraints.available_lexical_fields:
            pos_links = lexical_fields.get(lexical_field.value, {})
            for target_pos in edge_constraints.available_pos:
                # Resolve display-oriented surface forms to canonical vertices
                # before deduplication and later dictionary lookups.
                target_words.update(
                    target.lower() for target in pos_links.get(target_pos.value, ())
                )

        links_by_word[source_word] = tuple(
            SearchEdge(target_word) for target_word in sorted(target_words)
        )

    return links_by_word


class NodePair(NamedTuple):
    """Pair paths rooted at the start and target of a two-lane search.

    Attributes:
        start: Node reached from the start root.
        target: Node reached from the target root. At a meeting, both nodes
            refer to the same word. Roots can refer to distinct words.
    """

    start: SearchNode
    target: SearchNode

    @property
    def cost(self) -> float:
        """Return the combined cost of both solution lanes."""
        return self.start.cost + self.target.cost


@dataclass(slots=True, eq=False)
class Frontier:
    """Keep the cheapest discovered path per word and the words awaiting expansion.

    Expansion means reading a word's neighbours in the lane's direction. A cheaper later path can reopen
    a previously expanded word; equal or more expensive paths do not repeat its work.

    Attributes:
        root: Initial SearchNode for this lane, with zero cost/depth and no parent.
        _open: Priority queue containing at most one expansion candidate per word.
            Lower numeric scores are processed first; the node itself is obtained
            from best_by_word so an obsolete path cannot replace a cheaper one.
        best_by_word: Cheapest discovered SearchNode for each word, including words
            already expanded or removed by a queue-size limit.
    """

    root: SearchNode
    _open: pqdict[str, float] = field(
        default_factory=pqdict[str, float],
        init=False,
    )
    best_by_word: dict[str, SearchNode] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        """Seed the frontier's discovered state with its root node."""
        self.best_by_word[self.root.word] = self.root

    def __bool__(self) -> bool:
        """Return whether this frontier has a word in its OPEN set."""
        return bool(self._open)

    @property
    def minimum_queue_score(self) -> float:
        """Return the best OPEN score or infinity when exhausted."""
        queue_score = self._open.topvalue(None)
        return queue_score if queue_score is not None else float("inf")

    def admit(
        self,
        nodes: Iterable[SearchNode],
        cost_threshold: float,
    ) -> tuple[SearchNode, ...]:
        """Record strict path improvements within the current threshold.

        Args:
            nodes: Candidate path versions produced by expansion.
            cost_threshold: Exclusive bound on useful solution costs.

        Returns:
            Cheapest candidate per word that strictly improves the frontier's
            previous best path.
        """
        # Collapse duplicate children before comparing them with persistent
        # discovered state; only the cheapest version of each word can win.
        cheapest_batch_nodes: dict[str, SearchNode] = {}
        for node in nodes:
            if not node.cost < cost_threshold:
                continue
            previous_batch_node = cheapest_batch_nodes.get(node.word)
            if previous_batch_node is None or node.cost < previous_batch_node.cost:
                cheapest_batch_nodes[node.word] = node

        # Compare against every path previously found, including words removed
        # from the queue. Only a lower cost justifies searching the word again.
        admitted: list[SearchNode] = []
        for node in cheapest_batch_nodes.values():
            previous = self.best_by_word.get(node.word)
            if previous is not None and node.cost >= previous.cost:
                continue
            self.best_by_word[node.word] = node

            # A queued score belongs to the old path. Remove it so enqueue can
            # score the cheaper path before putting this word back in the queue.
            if node.word in self._open:
                del self._open[node.word]
            admitted.append(node)
        return tuple(admitted)

    async def enqueue(
        self,
        nodes: Iterable[SearchNode],
        scorer: TargetBoundScorer,
        *,
        cost_threshold: float,
        score_is_lower_bound: bool = False,
        terminal_words: frozenset[str] = frozenset(),
    ) -> None:
        """Score and queue admitted nodes eligible for expansion.

        Args:
            nodes: Nodes already accepted into discovered state.
            scorer: Prepared batch scorer used for queue score.
            cost_threshold: Exclusive bound on useful solution costs.
            score_is_lower_bound: Whether scores can safely be checked against
                ``cost_threshold`` instead of serving as ordering only.
            terminal_words: Words recorded as results but never expanded.

        Raises:
            ValueError: The scorer returns NaN for an eligible node.
        """
        # Boundary and terminal nodes remain valid discovered results but cannot
        # lead to an eligible continuation.
        continuations = tuple(
            node
            for node in nodes
            if node.cost + MIN_EDGE_COST < cost_threshold
            and node.word not in terminal_words
        )
        if not continuations:
            return

        # Score one admitted batch. NaN has no stable ordering; infinities are
        # valid for ordering-only scorers and naturally fail a finite bound.
        scores = await scorer(continuations)
        for node in continuations:
            score = scores[node]
            if math.isnan(score):
                raise ValueError(f"Scorer returned NaN for '{node.word}'.")
            if score_is_lower_bound and not score < cost_threshold:
                continue
            self._open[node.word] = score

    @property
    def queued_words(self) -> Collection[str]:
        """Return the words awaiting expansion without copying their neighbour lists."""
        return self._open.keys()

    def pop_batch(
        self,
        size: int | None,
        *,
        cost_threshold: float,
        score_is_lower_bound: bool = False,
    ) -> tuple[SearchNode, ...]:
        """Pop OPEN nodes that remain eligible to improve a solution.

        Args:
            size: Maximum live nodes to return, or ``None`` for the full queue.
            cost_threshold: Exclusive bound on useful solution costs.
            score_is_lower_bound: Whether ordered scores are solution lower
                bounds. If the best one fails, the whole OPEN set is pruned.

        Returns:
            Up to ``size`` current best nodes in ascending score order. Nodes outside
            the current threshold are omitted.
        """
        batch: list[SearchNode] = []
        size = size or len(self._open)
        while self._open and len(batch) < size:
            word, queue_score = self._open.popitem()

            # All remaining scores are at least this large, so a failed valid
            # lower bound exhausts the currently useful OPEN set.
            if score_is_lower_bound and not queue_score < cost_threshold:
                self._open = pqdict()
                break

            node = self.best_by_word[word]
            if not node.cost + MIN_EDGE_COST < cost_threshold:
                continue

            batch.append(node)

        return tuple(batch)

    def trim_queue(
        self,
        limit: int | None,
        *,
        cost_threshold: float,
        score_is_lower_bound: bool = False,
    ) -> None:
        """Retain the best eligible OPEN entries for a finite beam.

        Args:
            limit: Maximum entries to retain. ``None`` leaves an unrestricted
                OPEN set untouched.
            cost_threshold: Exclusive bound on useful solution costs.
            score_is_lower_bound: Whether scores may be pruned by the threshold.

        Discovered state is retained, so a later strict improvement to a
        trimmed word can enter the queue again.
        """
        if limit is None:
            return

        # Priority pops select the exact best eligible beam without scanning
        # entries that rank below its final member.
        retained: list[tuple[str, float]] = []
        while self._open and len(retained) < limit:
            word, queue_score = self._open.popitem()
            if score_is_lower_bound and not queue_score < cost_threshold:
                break
            node = self.best_by_word[word]
            if not node.cost + MIN_EDGE_COST < cost_threshold:
                continue
            retained.append((word, queue_score))

        # Discard only queued work. Keep the known paths so later visits must
        # still improve their costs before a word can enter the queue again.
        self._open = pqdict(retained)


class FrontierPair(NamedTuple):
    """Keep the discovered paths and expansion queues for two search roots.

    Attributes:
        start: Frontier whose paths begin at the game's start word.
        target: Frontier rooted at the target. Its reader determines whether
            paths follow outgoing links or predecessors in the original graph.
    """

    start: Frontier
    target: Frontier

    def opposite(self, frontier: Frontier) -> Frontier:
        """Return the frontier rooted at the other endpoint."""
        return self.target if frontier is self.start else self.start

    def minimum_pending_score(self) -> float:
        """Bound a new meeting when either lane can extend to an already seen word."""
        return min(self.start.minimum_queue_score, self.target.minimum_queue_score)

    def forward_reverse_cost_bound(self) -> float:
        """Bound an undiscovered route for forward/reverse readers of the same graph.

        Shared discovered vertices have already been checked for meetings. An
        undiscovered shorter route must therefore cross at least one further
        edge between the two pending path prefixes. MIN_EDGE_COST supplies that
        edge's lower bound. This requires unrestricted queues and path-cost
        lower-bound scores, as selected by the directed constructors.
        """
        return (
            self.start.minimum_queue_score
            + self.target.minimum_queue_score
            + MIN_EDGE_COST
        )


class FrontierSelection(Enum):
    """Choose which nonempty lane expands next.

    START expands only the start lane, keeping the target stationary.
    LOWEST_SCORE compares the lanes' best queued scores, alternating on ties.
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
        start_lookup: Reader for the start lane.
        target_lookup: Reader for the target lane. Directed search requires
            predecessors in the same graph. Collide requires successors.
        frontier_selection: Rule for choosing the next lane.
        remaining_cost_bound: Bound the cost of any still undiscovered solution
            from the pending queues. See FrontierPair.forward_reverse_cost_bound
            for reverse-graph assumptions. The default minimum also supports
            two outgoing Collide readers.
            Applied only when the scorer declares a suitable bound and queues
            are unrestricted.
        start_work: Estimate of work to expand the start lane's queued words.
        target_work: Corresponding estimate for the target lane. Defaults count words.
        stop_when_either_lane_exhausted: For two active lanes, end when one complete
            lane is exhausted. START always follows its own queue. This
            is valid for forward/reverse traversal of the same graph.
        queue_limit: Maximum queued words retained per lane, or None for all.
        batch_size: Maximum words read together, or None for the complete queue.
        max_cost: Exclusive maximum combined cost of a returned meeting.
        max_lane_cost: Exclusive maximum cost of either individual path.
        solution_observer: Called once when the first solution is published.
        max_solutions: Maximum number of strictly improving meetings to publish,
            or None to continue until the queues or resource limits are exhausted.
            The first answer counts as one. Equal-cost and worse meetings are
            discarded, and each expansion batch publishes at most one answer.
            A finite value can stop before the cheapest meeting is proved.


    max_cost bounds the complete route exclusively. max_lane_cost bounds either
    lane independently. Limits count move costs, with each dictionary move costing 1.
    A one-way search keeps the target as a discovered node and selects only START.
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
        solution_observer: Callable[[], None] | None = None,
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
        self.solution_observer = solution_observer
        self.max_solutions = max_solutions
        self.frontier_selection = frontier_selection
        self.remaining_cost_bound = remaining_cost_bound
        self.start_work, self.target_work = start_work, target_work

    @classmethod
    def one_way(
        cls,
        scorer: Scorer,
        *,
        link_lookup: LinkLookup = get_links,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = 8.0,
        max_solutions: PositiveInt | None = None,
        solution_observer: Callable[[], None] | None = None,
    ) -> GeneralisedShortestPathSearch:
        """Expand only the start lane, meeting the stationary target when it is reached.

        The unused target reader is the same callable. No reverse lookup or
        target-side scoring is performed. Queue scores declared as lower bounds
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
            solution_observer=solution_observer,
            max_solutions=max_solutions,
        )

    @classmethod
    def collide(
        cls,
        scorer: Scorer,
        *,
        link_lookup: LinkLookup = get_links,
        alternate_lanes: bool = False,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        max_cost: PositiveFloat = 8.0,
        max_solutions: PositiveInt | None = None,
        solution_observer: Callable[[], None] | None = None,
    ) -> GeneralisedShortestPathSearch:
        """Follow successors from both roots, retaining cheaper common-word meetings.

        alternate_lanes selects turn-taking rather than comparing queue scores.
        Other limits have the same meaning as the constructor, including a
        exclusive max_cost for each of the two returned paths.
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
            max_cost=math.inf,
            max_lane_cost=max_cost,
            solution_observer=solution_observer,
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
        max_solutions: PositiveInt | None = None,
        solution_observer: Callable[[], None] | None = None,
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
            solution_observer=solution_observer,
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
        max_solutions: PositiveInt | None = None,
        solution_observer: Callable[[], None] | None = None,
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
            solution_observer=solution_observer,
            max_solutions=max_solutions,
        )

    async def _run_search(
        self, solutions: AsyncGenerator[NodePair], timeout_seconds: float = math.inf
    ) -> NodePair | None:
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
        best_solution: NodePair | None = None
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
                        if best_solution is None and self.solution_observer is not None:
                            self.solution_observer()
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

    @staticmethod
    async def _expand_batch(
        nodes: Sequence[SearchNode],
        link_reader: LinkReader,
    ) -> list[SearchNode]:
        """Expand the nodes for which the reader returns outgoing links.

        Args:
            nodes: Priority-ordered nodes to expand.
            link_reader: Reader for the selected lane and game rules. The traversal
                has already restricted nodes to the remaining expansion allowance.

        Returns:
            Children of the queried nodes, retaining their traversal parents.
        """
        words = tuple(node.word for node in nodes)
        link_batch = await link_reader(words)

        # Re-associate each source's edges with its path node after the shared
        # query so accumulated cost, depth, and parentage remain lane-specific.
        children = [
            SearchNode(
                word=edge.target,
                cost=node.cost + edge.cost,
                depth=node.depth + 1,
                parent=node,
            )
            for node in nodes
            for edge in link_batch.get(node.word, ())
        ]
        return children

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
            return frontiers.start if frontiers.start else None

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
                start_work = self.start_work(frontiers.start.queued_words)
                target_work = self.target_work(frontiers.target.queued_words)
                return frontiers.target if target_work < start_work else frontiers.start

            case FrontierSelection.LOWEST_SCORE:
                if (
                    frontiers.start.minimum_queue_score
                    == frontiers.target.minimum_queue_score
                ):
                    return frontiers.opposite(previous)
                return min(available, key=lambda frontier: frontier.minimum_queue_score)

    async def _meeting_solutions(
        self,
        roots: NodePair,
        start_reader: LinkReader,
        target_reader: LinkReader,
        start_scorer: TargetBoundScorer,
        target_scorer: TargetBoundScorer,
        max_expansions: int = 1000,
    ) -> AsyncGenerator[NodePair]:
        """Yield cheaper meetings while counting all lane expansions in one local budget."""
        # Keep each root's cheapest discovered paths separately, even after expansion.
        frontiers = FrontierPair(Frontier(roots.start), Frontier(roots.target))
        best: NodePair | None = None
        previous = frontiers.target
        remaining = max_expansions
        await frontiers.start.enqueue(
            (roots.start,),
            start_scorer,
            cost_threshold=min(self.max_cost, self.max_lane_cost),
        )

        if self.frontier_selection is not FrontierSelection.START:
            await frontiers.target.enqueue(
                (roots.target,),
                target_scorer,
                cost_threshold=min(self.max_cost, self.max_lane_cost),
            )

        # A remaining-cost estimate concerns a fixed goal. Accumulated path costs
        # also bound two moving lanes, whose eventual meeting word is still unknown.
        single_direction = self.frontier_selection is FrontierSelection.START
        score_is_lower_bound = self.scorer.is_path_cost_lower_bound or (
            single_direction and self.scorer.is_goal_cost_lower_bound
        )
        terminal_words = (
            frozenset({roots.target.word}) if single_direction else frozenset()
        )
        # Cancellation and the expansion cap apply regardless of the neighbour provider.
        while (
            remaining > 0
            and (frontier := self._select_frontier(frontiers, previous)) is not None
        ):
            await asyncio.sleep(0)
            # Reader directions determine which queue bound is valid. A cost-bound
            # scorer permits completion once no pending route can beat the incumbent.
            if (
                best is not None
                and score_is_lower_bound
                and self._preserves_route_prefixes
                and self.remaining_cost_bound(frontiers) >= best.cost
            ):
                return
            # A path already as expensive as the best complete answer cannot improve it.
            # All edge costs are positive, so extending that path only increases its cost.
            threshold = (
                min(self.max_cost, self.max_lane_cost, best.cost)
                if best is not None
                else min(self.max_cost, self.max_lane_cost)
            )
            nodes = frontier.pop_batch(
                min(self.batch_size or remaining, remaining),
                cost_threshold=threshold,
                score_is_lower_bound=score_is_lower_bound,
            )
            if not nodes:
                continue
            # Both lanes spend the same request allowance, counted in expanded words.
            remaining -= len(nodes)
            previous = frontier
            reader, scorer = (
                (start_reader, start_scorer)
                if frontier is frontiers.start
                else (target_reader, target_scorer)
            )

            # Admitted paths remain available for meetings after leaving the queue.
            children = await self._expand_batch(nodes, reader)
            admitted = frontier.admit(children, threshold)
            improved = False
            meeting_limit = best.cost if best is not None else math.inf
            meeting_limit = min(meeting_limit, self.max_cost)
            for node in admitted:
                other = frontiers.opposite(frontier).best_by_word.get(node.word)
                if other is None:
                    continue
                meeting = (
                    NodePair(node, other)
                    if frontier is frontiers.start
                    else NodePair(other, node)
                )
                if meeting.cost < meeting_limit:
                    best, meeting_limit, improved = meeting, meeting.cost, True
                    threshold = min(self.max_cost, self.max_lane_cost, meeting.cost)

            # Publish before more scoring can suspend, preserving the incumbent on timeout.
            if improved:
                assert best is not None
                yield best
            await frontier.enqueue(
                admitted,
                scorer,
                cost_threshold=threshold,
                score_is_lower_bound=score_is_lower_bound,
                terminal_words=terminal_words,
            )
            frontier.trim_queue(
                self.queue_limit,
                cost_threshold=threshold,
                score_is_lower_bound=score_is_lower_bound,
            )

    async def _search_meeting(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints,
        max_expansions: int,
        timeout_seconds: float,
    ) -> NodePair | None:
        """Prepare both readers and scorers once and run their shared traversal."""
        if start == target:
            node = SearchNode(start, 0, 0)
            return NodePair(node, node)
        if max_expansions == 0 or timeout_seconds == 0:
            return None

        # Construction binds the lane directions. Each request binds only its rules and roots.
        roots = NodePair(SearchNode(start, 0, 0), SearchNode(target, 0, 0))
        async with ASYNC_SESSION_MAKER() as session:
            start_reader, target_reader = (
                partial(lookup, session=session, edge_constraints=edge_constraints)
                for lookup in (self.start_lookup, self.target_lookup)
            )
            start_scorer = await self.scorer.bind_target(
                roots.target, session, edge_constraints
            )
            target_scorer = (
                start_scorer
                if self.frontier_selection is FrontierSelection.START
                else await self.scorer.bind_target(
                    roots.start, session, edge_constraints
                )
            )
            return await self._run_search(
                self._meeting_solutions(
                    roots,
                    start_reader,
                    target_reader,
                    start_scorer,
                    target_scorer,
                    max_expansions,
                ),
                timeout_seconds,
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
