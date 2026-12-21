"""Database-backed constrained traversal of the dictionary word graph.

Traversal generators yield solutions whenever a cheaper route is discovered.
The shared runner owns their execution limits and retains the latest solution
when the expansion budget or its timeout ends.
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
from functools import partial
from typing import NamedTuple, Protocol, Self, final, runtime_checkable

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
    CollideSearchResult,
    EdgeConstraints,
    LookupWord,
    RegularSearchResult,
)
from search_agent.search.scoring import (
    Scorer,
    SearchNode,
    TargetBoundScorer,
)

MIN_EDGE_COST = 1.0


# Validate public inputs once. Lookup and scorer objects keep their existing Python interfaces.
CALL_VALIDATION = ConfigDict(arbitrary_types_allowed=True, strict=True)


class SearchEdge(NamedTuple):
    """Represent one outgoing graph transition.

    Attributes:
        target: Word reached by the transition.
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
    """Read outgoing links for words using the request's session and legal-link rules."""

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
        select(Dictionary.word, Dictionary.all_links).where(Dictionary.word.in_(source_words))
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
                target_words.update(target.lower() for target in pos_links.get(target_pos.value, ()))

        links_by_word[source_word] = tuple(SearchEdge(target_word) for target_word in sorted(target_words))

    return links_by_word


class ExpansionBudgetExhausted(Exception):
    """The operation has used every permitted outgoing-word expansion."""


@validate_call(config=CALL_VALIDATION)
def make_budgeted_link_reader(reader: LinkReader, max_expansions: NonNegativeInt) -> LinkReader:
    """Limit one operation's outgoing-word reads, shared across every search lane.

    A final batch reads the ordered prefix that fits. Every subsequent call raises
    ExpansionBudgetExhausted before invoking the underlying reader. Reopened words
    consume another expansion. Create a fresh reader for each public operation.
    """
    remaining = max_expansions

    async def read_links(words: Sequence[str]) -> LinkBatch:
        """Yield for cooperative timeouts, then read at most the remaining word budget."""
        nonlocal remaining
        # In-memory lookups may complete synchronously. Yield so asyncio can deliver cancellation.
        await asyncio.sleep(0)
        if remaining == 0:
            raise ExpansionBudgetExhausted
        selected = words[:remaining]
        remaining -= len(selected)
        return await reader(selected)

    return read_links


class NodePair(NamedTuple):
    """Pair the two lane nodes that form a collide solution.

    Attributes:
        start: Meeting node reached from the start root.
        target: Same meeting word reached from the target root.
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

    Expansion means reading a word's outgoing links. A cheaper later path can reopen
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
            if node.cost + MIN_EDGE_COST < cost_threshold and node.word not in terminal_words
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


class CollideFrontiers(NamedTuple):
    """Pair the two lanes that expand toward a common dictionary word.

    Attributes:
        start: Frontier whose paths begin at the game's start word.
        target: Frontier whose paths begin at the game's target word. It follows
            outgoing links too; it does not traverse a reversed graph.
    """

    start: Frontier
    target: Frontier

    def opposite(self, frontier: Frontier) -> Frontier:
        """Return the frontier expanding from the other collide root."""
        return self.target if frontier is self.start else self.start


class _ShortestPathSearch:
    """Share queue limits, scoring and batch expansion between route objectives."""

    @validate_call(config=CALL_VALIDATION)
    def __init__(
        self,
        scorer: Scorer,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        solution_found_callback: Callable[[], None] | None = None,
        max_cost: PositiveFloat = 8.0,
        *,
        link_lookup: LinkLookup = get_links,
    ):
        """Configure frontier ordering, retention, and solution limits.

        Args:
            scorer: Strategy used to assign expansion queue scores.
            link_lookup: Read outgoing links using the words, session and game rules.
                The default queries PostgreSQL. Alternatives must honor SearchEdge costs.
            queue_limit: Maximum live entries retained per frontier, or
                ``None`` for an unrestricted queue.
            batch_size: Live nodes expanded per iteration, or ``None`` for the
                complete current queue.
            solution_found_callback: Callback when the first valid route is discovered.
            max_cost: Exclusive result-cost limit. Collide search_collide applies it
                to each lane independently.

        Raises:
            pydantic.ValidationError: Arguments violate their declared type or range constraints.
        """
        # Retain the settings used by both public route-search operations.
        self.link_lookup = link_lookup
        self.scorer = scorer
        self.queue_limit = queue_limit
        self.batch_size = batch_size
        self.solution_observer = solution_found_callback
        self.max_cost = max_cost

    async def _run_search[Solution](
        self, solutions: AsyncGenerator[Solution], timeout_seconds: float = math.inf
    ) -> Solution | None:
        """Consume improving solutions under one traversal timeout.

        Args:
            solutions: Traversal that yields its first route and each cheaper
                replacement before awaiting more work. Its reader enforces the
                expansion budget and yields control so asyncio can deliver cancellation.
            timeout_seconds: Maximum traversal duration in seconds. Infinity
                schedules no timer. Public search methods validate this value.

        Returns:
            Last yielded solution, or None if none was found before traversal
            finished, exhausted its expansion budget, or reached its own timeout.

        The solution observer is called once, when the first solution arrives.
        The generator is closed before returning or propagating an error.
        Caller cancellation and lookup failures, including their TimeoutError,
        propagate normally.
        """
        # Retain results outside traversal so interrupting its next await cannot lose them.
        best_solution: Solution | None = None
        timer = asyncio.timeout(None if math.isinf(timeout_seconds) else timeout_seconds)

        # Close suspended traversal on every exit. Suppress only the limits owned here.
        async with aclosing(solutions):
            try:
                async with timer:
                    async for solution in solutions:
                        # Notify once for first-solution measurements, independent of route type.
                        if best_solution is None and self.solution_observer is not None:
                            self.solution_observer()
                        best_solution = solution
            except ExpansionBudgetExhausted:
                pass
            except TimeoutError:
                # Check that the error was raised by the local timer here and not something else 
                if not timer.expired():
                    raise

        return best_solution

    @property
    def options_display(self) -> list[str]:
        """Return configured frontier and scorer options."""
        return [
            f"QueueLimit: {self.queue_limit}",
            f"BatchSize: {self.batch_size}",
            f"MaxCost: {self.max_cost:g}",
            f"Scorer: {self.scorer}",
        ]

    def __repr__(self) -> str:
        """Return the search_collide name and configured options."""
        return f"{self.__class__.__name__} ({', '.join(self.options_display)})"

    @staticmethod
    async def _expand_batch(
        nodes: Sequence[SearchNode],
        link_reader: LinkReader,
    ) -> list[SearchNode]:
        """Expand the nodes for which the reader returns outgoing links.

        Args:
            nodes: Priority-ordered nodes to expand.
            link_reader: Reader that may return only the prefix fitting its remaining budget.

        Returns:
            Children of the queried nodes. Budget exhaustion raises before a further lookup.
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

    @classmethod
    def beam_search(
        cls,
        scorer: Scorer,
        beam_width: PositiveInt = 10,
        *,
        max_cost: PositiveFloat = 8.0,
        link_lookup: LinkLookup = get_links,
    ) -> Self:
        """Create a breadth-batched beam-search_collide configuration.

        Args:
            scorer: Strategy used to prioritize frontier nodes.
            beam_width: Maximum live entries retained per frontier.
            max_cost: Exclusive result-cost limit per regular path or collide
                lane. Positive infinity imposes no additional cost cap.

        Returns:
            Search that expands each retained frontier batch before trimming it
            back to ``beam_width`` entries.
        """
        return cls(
            scorer=scorer,
            queue_limit=beam_width,
            batch_size=None,
            max_cost=max_cost,
            link_lookup=link_lookup,
        )

    @classmethod
    def best_first_search(
        cls,
        scorer: Scorer,
        *,
        max_cost: PositiveFloat = 8.0,
        link_lookup: LinkLookup = get_links,
    ) -> Self:
        """Create an unrestricted best-first configuration.

        Args:
            scorer: Strategy used to prioritize frontier nodes.
            max_cost: Exclusive result-cost limit per regular path or collide
                lane. Positive infinity imposes no additional cost cap.

        Returns:
            Search that retains the complete live queue and expands one node per
            iteration.
        """
        return cls(
            scorer=scorer,
            queue_limit=None,
            batch_size=1,
            max_cost=max_cost,
            link_lookup=link_lookup,
        )


class RegularShortestPathSearch(_ShortestPathSearch):
    """Find a cheapest discovered directed route to a fixed target."""

    def _regular_cost_threshold(
        self,
        frontier: Frontier,
        target: str,
    ) -> float:
        """Limit continuation costs using the best target path found so far.

        Args:
            frontier: Discovered paths for this regular-search_collide operation.
            target: Lowercase destination used to find the current best target node.

        Returns:
            Smaller of the configured exclusive max_cost and the known target-path cost,
            or just max_cost when the target has not been discovered.
        """

        incumbent = frontier.best_by_word.get(target)
        if incumbent is None:
            return self.max_cost
        return min(self.max_cost, incumbent.cost)

    async def _regular_solutions(
        self,
        start: SearchNode,
        target: str,
        link_reader: LinkReader,
        node_scorer: TargetBoundScorer,
    ) -> AsyncGenerator[SearchNode]:
        """Yield each cheaper route found by one prepared frontier.

        Args:
            start: Root node for regular search.
            target: Normalized terminal word, distinct from the root word.
            link_reader: Outgoing-link lookup enforcing the operation's expansion budget.
            node_scorer: Scorer prepared for the fixed target.

        Yields:
            First discovered target node and every strictly cheaper replacement.
            Each solution is yielded before scoring further candidates, allowing
            _run_search to preserve it if later work reaches a resource limit.
            Traversal propagates reader exhaustion, cancellation, and errors.
        """
        # The target is terminal: discovery records an incumbent, but the target
        # itself never consumes another expansion.
        frontier = Frontier(start)
        score_is_lower_bound = self.scorer.is_regular_lower_bound
        terminal_words = frozenset({target})
        await frontier.enqueue(
            (start,),
            node_scorer,
            cost_threshold=self._regular_cost_threshold(frontier, target),
            score_is_lower_bound=score_is_lower_bound,
            terminal_words=terminal_words,
        )

        # Expand queued paths while they can improve the cheapest known target route.
        while frontier:
            cost_threshold = self._regular_cost_threshold(frontier, target)

            nodes = frontier.pop_batch(
                self.batch_size,
                cost_threshold=cost_threshold,
                score_is_lower_bound=score_is_lower_bound,
            )
            if not nodes:
                continue

            # Retain every child supplied by the reader, including a partial final batch.
            children = await self._expand_batch(nodes, link_reader)
            previous_solution = frontier.best_by_word.get(target)
            admitted = frontier.admit(children, cost_threshold)

            # Publish a cheaper route before scoring more candidates can suspend traversal.
            solution = frontier.best_by_word.get(target)
            if solution is not None and solution is not previous_solution:
                yield solution

            # A newly cheaper route tightens the bound before candidates enter the queue.
            cost_threshold = self._regular_cost_threshold(frontier, target)
            await frontier.enqueue(
                admitted,
                node_scorer,
                cost_threshold=cost_threshold,
                score_is_lower_bound=score_is_lower_bound,
                terminal_words=terminal_words,
            )
            frontier.trim_queue(
                self.queue_limit,
                cost_threshold=cost_threshold,
                score_is_lower_bound=score_is_lower_bound,
            )

    @final
    @validate_call(config=CALL_VALIDATION)
    async def search_regular(
        self,
        start: LookupWord,
        target: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
        max_expansions: NonNegativeInt = 1000,
        *,
        timeout_seconds: NonNegativeFloat = math.inf,
    ) -> RegularSearchResult | None:
        """Search for a directed path from one word to another.

        Args:
            start: Source word, converted according to LookupWord.
            target: Destination word, converted according to LookupWord.
            edge_constraints: Dictionary link representation, lexical fields,
                and target POS buckets available to traversal.
            timeout_seconds: Cooperative timeout for traversal after target preparation.
                Synchronous work may overrun until the reader next yields to the event loop.
            max_expansions: Maximum source words expanded by this operation.

        Returns:
            Complete start-to-target path, or ``None`` when no path is
            discovered within the configured cost, queue, and expansion limits.

        Raises:
            pydantic.ValidationError: An endpoint, budget, or timeout violates its
                declared constraints.
        """
        # Equal normalized endpoints need no graph reads or model preparation.
        if start == target:
            return RegularSearchResult(start_path=(start,))

        if max_expansions == 0 or timeout_seconds == 0:
            return None

        # Prepare one session, plain link lookup, and fixed-target scorer for the
        # complete search operation.
        start_node = SearchNode(start, 0.0, 0)
        target_node = SearchNode(target, 0.0, 0)
        async with ASYNC_SESSION_MAKER() as session:
            link_reader = make_budgeted_link_reader(
                partial(self.link_lookup, session=session, edge_constraints=edge_constraints),
                max_expansions,
            )
            node_scorer = await self.scorer.bind_target(target_node, session, edge_constraints)
            # The runner owns stopping and result retention outside the traversal generator.
            solution = await self._run_search(
                self._regular_solutions(start_node, target, link_reader, node_scorer),
                timeout_seconds,
            )

        return RegularSearchResult(start_path=solution.path) if solution is not None else None


class CollideShortestPathSearch(_ShortestPathSearch):
    """Find outgoing paths from two roots to a common word.

    Attributes:
        alternate_lanes: Expand nonempty lanes in turn instead of comparing their scores.
    """

    def __init__(
        self,
        scorer: Scorer,
        queue_limit: PositiveInt | None = None,
        batch_size: PositiveInt | None = 1,
        solution_observer: Callable[[], None] | None = None,
        max_cost: PositiveFloat = 8.0,
        *,
        alternate_lanes: bool = False,
        link_lookup: LinkLookup = get_links,
    ) -> None:
        """Configure shared queue limits and the Collide-specific lane selection."""
        super().__init__(
            scorer,
            queue_limit,
            batch_size,
            solution_observer,
            max_cost,
            link_lookup=link_lookup,
        )
        self.alternate_lanes = alternate_lanes

    @staticmethod
    def _select_frontier(
        frontiers: CollideFrontiers,
        previous: Frontier,
        alternate: bool = False,
    ) -> Frontier | None:
        """Select the next collide frontier by live minimum queue score.

        Args:
            frontiers: Start and target lanes participating in the search_collide.
            previous: Lane selected on the previous iteration.
            alternate: Whether to always alternate lanes instead of selecting the lowest-score one.

        Returns:
            Nonempty frontier with the lowest queue score, alternating away from
            ``previous`` when both minima are equal, or ``None`` when exhausted.
        """
        available = [frontier for frontier in frontiers if frontier]
        # Alternation prevents opposite-root score scales from starving one lane.
        if alternate:
            opposite = frontiers.opposite(previous)
            if opposite:
                return opposite
            return previous if previous else None
        if not available:
            return None

        minimum_queue_score = min(frontier.minimum_queue_score for frontier in available)
        tied = [frontier for frontier in available if frontier.minimum_queue_score == minimum_queue_score]
        if len(tied) == 1:
            return tied[0]

        # Equal queue scores alternate lanes instead of systematically favoring
        # the start frontier.
        opposite = frontiers.opposite(previous)
        return next(frontier for frontier in tied if frontier is opposite)

    @staticmethod
    def _meeting_solution(
        frontiers: CollideFrontiers,
        frontier: Frontier,
        node: SearchNode,
    ) -> NodePair | None:
        """Build a collide solution when both lanes discovered one word.

        Args:
            frontiers: Both collide lanes and their discovered state.
            frontier: Lane that admitted ``node``.
            node: Newly admitted path version.

        Returns:
            Start/target node pair for the common word, or ``None`` when the
            opposite lane has not discovered it.
        """
        opposite_node = frontiers.opposite(frontier).best_by_word.get(node.word)
        if opposite_node is None:
            return None
        if frontier is frontiers.start:
            return NodePair(node, opposite_node)
        return NodePair(opposite_node, node)

    @classmethod
    def _record_collisions(
        cls,
        frontiers: CollideFrontiers,
        frontier: Frontier,
        nodes: Iterable[SearchNode],
        best_solution: NodePair | None,
    ) -> NodePair | None:
        """Update an incumbent with collisions from newly admitted nodes.

        Args:
            frontiers: Both collide lanes and their discovered state.
            frontier: Lane that admitted ``nodes``.
            nodes: Strict path improvements to inspect for meetings.
            best_solution: Cheapest collision discovered before this batch.

        Returns:
            Cheapest prior or newly formed collision.
        """
        for node in nodes:
            solution = cls._meeting_solution(frontiers, frontier, node)
            if solution is not None and (best_solution is None or solution.cost < best_solution.cost):
                best_solution = solution
        return best_solution

    def _collide_cost_threshold(
        self,
        best_solution: NodePair | None,
    ) -> float:
        """Bound lane cost using the configured cap and best known meeting.

        Args:
            best_solution: Lowest combined-cost meeting found so far, or None before one
                is known. A lane at that combined cost cannot improve the full solution.

        Returns:
            Exclusive per-lane limit. Opposite-root heuristic scores do not bound the
            cost to a future common descendant, so they are not used to discard paths.
        """
        if best_solution is None:
            return self.max_cost
        return min(self.max_cost, best_solution.cost)

    @staticmethod
    def _fixed_scorer_for_frontier(
        frontier: Frontier,
        frontiers: CollideFrontiers,
        start_scorer: TargetBoundScorer,
        target_scorer: TargetBoundScorer,
    ) -> TargetBoundScorer:
        """Choose the scorer prepared for this lane's fixed opposite root.

        Args:
            frontier: Lane whose pending words are being scored.
            frontiers: Named start and target lanes identifying which one is active.
            start_scorer: Batch scorer prepared against the original target root.
            target_scorer: Batch scorer prepared against the original start root.

        Returns:
            start_scorer for the start lane, otherwise target_scorer. The scoring target
            does not move when the opposite lane discovers a new word.
        """
        return start_scorer if frontier is frontiers.start else target_scorer

    async def _collide_solutions(
        self,
        roots: NodePair,
        link_reader: LinkReader,
        start_scorer: TargetBoundScorer,
        target_scorer: TargetBoundScorer,
    ) -> AsyncGenerator[NodePair]:
        """Yield cheaper meeting paths using fixed-root queue scores.

        Args:
            roots: Distinct zero-cost root nodes, one for each lane.
            link_reader: Outgoing-link lookup shared by both lanes.
            start_scorer: Start-lane scorer bound to the target root.
            target_scorer: Target-lane scorer bound to the start root.

        Yields:
            First discovered meeting and every strictly cheaper replacement.
            Each solution is yielded before scoring further candidates, allowing
            _run_search to preserve it if later work reaches a resource limit.
            Traversal propagates reader exhaustion, cancellation, and errors.
        """
        # Seed both roots in persistent discovered state before either lane
        # expands, allowing every later improvement to check for a meeting.
        frontiers = CollideFrontiers(Frontier(roots.start), Frontier(roots.target))
        cost_threshold = self._collide_cost_threshold(None)
        best_solution: NodePair | None = None
        await frontiers.start.enqueue((roots.start,), start_scorer, cost_threshold=cost_threshold)
        await frontiers.target.enqueue((roots.target,), target_scorer, cost_threshold=cost_threshold)

        # Select a lane until neither queue contains a useful continuation.
        previous_frontier = frontiers.target

        while (
            frontier := self._select_frontier(frontiers, previous_frontier, self.alternate_lanes)
        ) is not None:
            previous_frontier = frontier
            cost_threshold = self._collide_cost_threshold(best_solution)
            nodes = frontier.pop_batch(
                self.batch_size,
                cost_threshold=cost_threshold,
            )
            if not nodes:
                continue

            # Collision checks use admitted improvements rather than transient
            # queue entries, so the lanes need not reach a word simultaneously.
            children = await self._expand_batch(nodes, link_reader)
            scorer = self._fixed_scorer_for_frontier(frontier, frontiers, start_scorer, target_scorer)
            admitted = frontier.admit(children, cost_threshold)
            previous_solution = best_solution
            best_solution = self._record_collisions(frontiers, frontier, admitted, best_solution)

            # Publish a cheaper meeting before scoring more candidates can suspend traversal.
            if best_solution is not None and best_solution is not previous_solution:
                yield best_solution

            # A newly cheaper meeting tightens both lanes' useful continuation costs.
            cost_threshold = self._collide_cost_threshold(best_solution)
            await frontier.enqueue(
                admitted,
                scorer,
                cost_threshold=cost_threshold,
            )
            frontier.trim_queue(
                self.queue_limit,
                cost_threshold=cost_threshold,
            )

    @final
    @validate_call(config=CALL_VALIDATION)
    async def search_collide(
        self,
        start: LookupWord,
        target: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
        max_expansions: NonNegativeInt = 1000,
        *,
        timeout_seconds: NonNegativeFloat = math.inf,
    ) -> CollideSearchResult | None:
        """Follow links from both endpoints to find a word both sides can reach.

        Args:
            start: First root word, converted according to LookupWord.
            target: Second root word, converted according to LookupWord.
            edge_constraints: Dictionary link representation, lexical fields,
                and target POS buckets shared by both lanes.
            timeout_seconds: Cooperative timeout for traversal after target preparation.
                Synchronous work may overrun until the reader next yields to the event loop.
            max_expansions: Maximum source words expanded across both lanes.

        Returns:
            Two root-to-meeting paths, or ``None`` when no collision is
            discovered within the configured cost, queue, and expansion limits.

        Raises:
            pydantic.ValidationError: An endpoint, budget, or timeout violates its
                declared constraints.
        """
        # Equal normalized endpoints already meet without expanding either lane.
        if start == target:
            return CollideSearchResult(
                start_path=(start,),
                target_path=(target,),
            )

        if max_expansions == 0 or timeout_seconds == 0:
            return None

        # Both lanes share a session and expansion reader so every expanded word
        # consumes the same operation-level budget.
        roots = NodePair(
            start=SearchNode(start, 0.0, 0),
            target=SearchNode(target, 0.0, 0),
        )
        async with ASYNC_SESSION_MAKER() as session:
            link_reader = make_budgeted_link_reader(
                partial(self.link_lookup, session=session, edge_constraints=edge_constraints),
                max_expansions,
            )
            start_scorer = await self.scorer.bind_target(roots.target, session, edge_constraints)
            target_scorer = await self.scorer.bind_target(roots.start, session, edge_constraints)
            # Both lanes report improvements to the same runner and share its stopping limits.
            solution = await self._run_search(
                self._collide_solutions(roots, link_reader, start_scorer, target_scorer),
                timeout_seconds,
            )

        return (
            CollideSearchResult(
                start_path=solution.start.path,
                target_path=solution.target.path,
            )
            if solution is not None
            else None
        )
