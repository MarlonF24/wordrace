"""Exercise weighted traversal, queue ownership, limits, and contextual scorers."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Collection
from unittest.mock import MagicMock, patch

import igraph as ig
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from search_agent.db import GameMode
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
    SearchPolicy,
)
from search_agent.search.generalised_search.algorithm import (
    FrontierSelection,
    GeneralisedShortestPathSearch,
    SearchNodePair,
    SearchProgress,
)
from search_agent.search.generalised_search.contracts import SearchLink, SearchNode
from search_agent.search.generalised_search.frontier import (
    BoundScorer,
    Frontier,
    FrontierView,
    LinkBatch,
    Scores,
)
from search_agent.search.generalised_search.scoring import (
    AStarScorer,
    CallableHeuristic,
    Scorer,
    UniformCostScorer,
)
from search_agent.search.generalised_search.scoring.heuristic import BoundHeuristic
from search_agent.search.generalised_search.scoring.informed import make_policy_scorer


class InMemoryLinkLookup:
    """Share synthetic edges and call accounting across request-bound readers."""

    def __init__(
        self,
        graph: dict[str, tuple[SearchLink, ...]],
        direction: EdgeDirection = EdgeDirection.OUTGOING,
    ) -> None:
        """Retain synthetic outgoing edges, direction, and a log of bound rule sets."""
        self.graph, self.direction = graph, direction
        self.calls: list[str] = []
        self.batches: list[tuple[str, ...]] = []
        self.bindings: list[EdgeConstraints] = []

    def bind_constraints(self, rules: EdgeConstraints) -> MemoryReader:
        """Retain immutable rules without copying graph contents."""
        self.bindings.append(rules)
        return MemoryReader(
            self, LinkLookupConstraints.from_rules(rules, self.direction)
        )

    def estimate_work(self, words: Collection[str]) -> int:
        return sum(len(self.graph.get(word, ())) for word in words)


class MemoryReader:
    """Read one synthetic graph under declared traversal constraints."""

    def __init__(
        self, owner: InMemoryLinkLookup, constraints: LinkLookupConstraints
    ) -> None:
        self.owner, self.constraints = owner, constraints

    async def __call__(self, words: Collection[str]) -> LinkBatch:
        """Record the requested batch and return configured links for each source."""
        self.owner.calls.extend(words)
        self.owner.batches.append(tuple(words))
        return {word: self.owner.graph.get(word, ()) for word in words}


class StaticScorer(Scorer, BoundScorer):
    """Supply deterministic priorities and independently declared bound promises."""

    def __init__(
        self,
        values: dict[str, float] | None = None,
        *,
        current_bound: bool = False,
        total_bound: bool = False,
    ) -> None:
        """Retain fixed priorities and independently chosen promises for pruning tests."""
        self.values = values or {}
        self.current_bound, self.total_bound = current_bound, total_bound

    async def bind_frontiers(
        self, own_frontier: FrontierView, opposing_frontier: FrontierView
    ) -> BoundScorer:
        return self

    async def __call__(self, nodes: Collection[SearchNode]) -> Scores[SearchNode]:
        return {node: self.values.get(node.word, node.cost) for node in nodes}

    @property
    def is_upper_bounded_by_current_cost(self) -> bool:
        return self.current_bound

    @property
    def is_lower_bound_on_total_cost(self) -> bool:
        return self.total_bound


def make_frontier(scorer: BoundScorer | None = None) -> Frontier:
    """Create a ready frontier without implicitly queueing its root."""
    frontier = Frontier(
        "root", InMemoryLinkLookup({}).bind_constraints(EdgeConstraints())
    )
    frontier.attach_scorer(scorer if scorer is not None else UniformCostScorer())
    return frontier


def reverse_links(
    graph: dict[str, tuple[SearchLink, ...]],
) -> dict[str, tuple[SearchLink, ...]]:
    """Invert synthetic edges without changing weights."""
    incoming: dict[str, list[SearchLink]] = {}
    for source, edges in graph.items():
        for edge in edges:
            incoming.setdefault(edge.target, []).append(SearchLink(source, edge.cost))
    return {word: tuple(edges) for word, edges in incoming.items()}


@pytest.mark.parametrize("batch_size", [1, 2, 20, None])
def test_weighted_regular_and_collide_match_exact_oracles(
    batch_size: int | None,
) -> None:
    """Cycles, asymmetric layers, and unreachable pairs preserve cheapest costs."""

    async def check() -> None:
        """Compare weighted routes with exact costs for both game objectives."""
        rng = np.random.default_rng(42)
        for _ in range(3):
            edges = [
                (s, t)
                for s in range(7)
                for t in range(7)
                if s != t and rng.random() < 0.22
            ]
            oracle = ig.Graph(n=7, edges=edges, directed=True)
            weights = [float(rng.integers(1, 7)) for _ in edges]
            distances = np.asarray(oracle.distances(weights=weights))
            graph = {
                str(s): tuple(
                    SearchLink(str(t), cost)
                    for (a, t), cost in zip(edges, weights)
                    if a == s
                )
                for s in range(7)
            }
            outgoing, incoming = (
                InMemoryLinkLookup(graph),
                InMemoryLinkLookup(reverse_links(graph), EdgeDirection.INCOMING),
            )
            regular = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
                outgoing, incoming, batch_size=batch_size
            )
            collide = GeneralisedShortestPathSearch.collide(
                UniformCostScorer(),
                link_lookup=outgoing,
                batch_size=batch_size,
                max_cost=math.inf,
            )
            for source in range(7):
                for target in range(7):
                    for search, expected in (
                        (regular, distances[source, target]),
                        (collide, float(np.min(distances[source] + distances[target]))),
                    ):
                        result = await search.search(str(source), str(target))
                        assert (result is None) == math.isinf(expected)
                        if result is not None:
                            assert result.cost == expected

    asyncio.run(check())


def test_reopening_propagates_improvements_and_solution_limit() -> None:
    """A cheaper expanded path improves its descendants and counts as a new answer."""

    async def check() -> None:
        """Verify that cheaper discoveries propagate through previously expanded words."""
        graph = {
            "start": (SearchLink("shared", 5), SearchLink("detour")),
            "shared": (SearchLink("goal"),),
            "detour": (SearchLink("shared"),),
        }
        for limit, expected in ((1, 6), (2, 3), (None, 3)):
            search = GeneralisedShortestPathSearch.one_way(
                StaticScorer({"shared": 0, "detour": 10}),
                link_lookup=InMemoryLinkLookup(graph),
                max_solutions=limit,
            )
            result = await search.search("start", "goal")
            assert result is not None and result.cost == expected
            if expected == 3:
                assert result.start_path == ("start", "detour", "shared", "goal")

    asyncio.run(check())


def test_open_replacement_and_beam_retention() -> None:
    """Invalidate old priorities immediately and retain trimmed paths for meetings."""

    async def check() -> None:
        """Exercise stale-priority removal and reuse of beam-trimmed admitted paths."""
        frontier = make_frontier(StaticScorer({"word": math.inf}))
        root = frontier.best_by_word["root"]
        old = frontier._admit((SearchNode("word", 5, 1, root),), admission_cost_limit=8)
        await frontier.enqueue(
            old, continuation_cost_limit=7, fixed_target_score_limit=None
        )
        replacement = SearchNode("word", 2, 2, root)
        admitted = frontier._admit((replacement,), admission_cost_limit=8)
        assert "word" not in frontier.open
        assert frontier.best_by_word["word"] is replacement
        await frontier.enqueue(
            admitted, continuation_cost_limit=2, fixed_target_score_limit=None
        )
        assert not frontier.open
        await frontier.enqueue(
            admitted, continuation_cost_limit=7, fixed_target_score_limit=None
        )
        assert frontier.open["word"] == math.inf

        # A beam preserves discovered paths, and equal-cost rediscovery cannot undo trimming.
        frontier.trim_queue(0, continuation_cost_limit=7, fixed_target_score_limit=None)
        assert not frontier.open and "word" in frontier.best_by_word
        assert frontier._admit((replacement,), admission_cost_limit=8) == ()
        cheaper = frontier._admit(
            (SearchNode("word", 1, 1, root),), admission_cost_limit=8
        )
        await frontier.enqueue(
            cheaper, continuation_cost_limit=7, fixed_target_score_limit=None
        )
        assert "word" in frontier.open

    asyncio.run(check())


@pytest.mark.parametrize("cap,found", [(1.0, False), (1.5, True), (2.0, True)])
def test_boundary_meeting_needs_no_continuation(cap: float, found: bool) -> None:
    """A boundary child can finish a route below an exclusive cost cap."""

    async def check() -> None:
        """Accept a boundary meeting without scoring or expanding its completed path."""
        lookup = InMemoryLinkLookup({"s": (SearchLink("t"),)})
        search = GeneralisedShortestPathSearch.one_way(
            UniformCostScorer(), link_lookup=lookup, max_cost=cap
        )
        assert (await search.search("s", "t") is not None) == found
        assert lookup.calls == (["s"] if found else [])

    asyncio.run(check())


def test_combined_lane_and_exhaustion_limits() -> None:
    """Combined caps differ from lane caps, which can require continuing one side."""

    async def check() -> None:
        """Apply combined-solution and individual-lane limits to the same graph."""
        lookup = InMemoryLinkLookup(
            {"s": (SearchLink("m", 2),), "t": (SearchLink("m", 2),)}
        )
        for total, lane, found in ((4, math.inf, False), (5, 2, False), (5, 3, True)):
            search = GeneralisedShortestPathSearch.collide(
                UniformCostScorer(),
                link_lookup=lookup,
                max_cost=total,
                max_lane_cost=lane,
            )
            assert (await search.search("s", "t") is not None) == found
        graph = {
            "s": (SearchLink("a"),),
            "a": (SearchLink("b"),),
            "b": (SearchLink("c"),),
            "c": (SearchLink("t"),),
        }
        search = GeneralisedShortestPathSearch(
            UniformCostScorer(),
            start_lookup=InMemoryLinkLookup(graph),
            target_lookup=InMemoryLinkLookup(
                reverse_links(graph), EdgeDirection.INCOMING
            ),
            frontier_selection=FrontierSelection.LEAST_WORK,
            max_cost=math.inf,
            max_lane_cost=3,
        )
        result = await search.search("s", "t")
        assert result is not None and result.cost == 4

    asyncio.run(check())


def test_shared_budgets_partial_batches_and_dead_ends() -> None:
    """Words read across both lanes consume one allowance, independently of children."""

    async def check() -> None:
        """Count dead ends and partial batches against the shared expansion budget."""
        graph = {
            "s": (SearchLink("a"), SearchLink("b"), SearchLink("c")),
            "a": (SearchLink("m"),),
            "t": (SearchLink("m"),),
        }
        for budget in (0, 1, 2, 3, 5):
            for collide_mode in (False, True):
                lookup = InMemoryLinkLookup(graph)
                factory = (
                    GeneralisedShortestPathSearch.collide
                    if collide_mode
                    else GeneralisedShortestPathSearch.one_way
                )
                search = factory(
                    UniformCostScorer(),
                    link_lookup=lookup,
                    batch_size=None,
                    max_cost=math.inf,
                )
                result = await search.search(
                    "s", "t" if collide_mode else "m", max_expansions=budget
                )
                assert len(lookup.calls) <= budget
                assert (result is not None) == (budget >= (3 if collide_mode else 2))
        dead = InMemoryLinkLookup({})
        assert (
            await GeneralisedShortestPathSearch.collide(
                UniformCostScorer(), link_lookup=dead
            ).search("s", "t", max_expansions=1)
            is None
        )
        assert len(dead.calls) == 1

    asyncio.run(check())


def test_fixed_target_promises_do_not_bound_collide_solutions() -> None:
    """A high root-distance score cannot prune a cheaper common descendant."""

    async def check() -> None:
        """Keep a cheap common descendant despite expensive paths to the opposite root."""
        graph = {
            "s": (SearchLink("early", 5), SearchLink("left")),
            "t": (SearchLink("early", 4), SearchLink("right")),
            "left": (SearchLink("m"),),
            "right": (SearchLink("m"),),
        }
        scorer = StaticScorer(
            {"s": 0, "t": 0, "early": 0, "left": 10, "right": 10, "m": 20},
            total_bound=True,
        )
        search = GeneralisedShortestPathSearch.collide(
            scorer, link_lookup=InMemoryLinkLookup(graph), max_cost=10
        )
        frontiers = await search._prepare_frontiers(
            SearchNodePair(SearchNode("s", 0, 0), SearchNode("t", 0, 0)),
            EdgeConstraints(),
        )
        assert [
            meeting.cost
            async for meeting in search._meeting_solutions(
                frontiers, max_expansions=1000, progress=SearchProgress()
            )
        ] == [9, 4]
        for bound, expected in ((True, ["s"]), (False, ["s", "a", "b"])):
            lookup = InMemoryLinkLookup(
                {"s": (SearchLink("t", 5), SearchLink("a")), "a": (SearchLink("b"),)}
            )
            search = GeneralisedShortestPathSearch.one_way(
                StaticScorer({"a": 5, "b": 5}, total_bound=bound), link_lookup=lookup
            )
            assert await search.search("s", "t") is not None
            assert lookup.calls == expected

    asyncio.run(check())


class ContextScorer(Scorer):
    """Read current opposite OPEN while keeping already stored priorities fixed."""

    async def bind_frontiers(
        self, own_frontier: FrontierView, opposing_frontier: FrontierView
    ) -> BoundScorer:
        """Capture both live frontier views for later queue-state observations."""

        class BoundContextScorer(BoundScorer):
            """Retain a live view rather than a reference to its original queue."""

            async def __call__(
                self, nodes: Collection[SearchNode]
            ) -> Scores[SearchNode]:
                return {node: float(len(opposing_frontier.open)) for node in nodes}

        return BoundContextScorer()


def test_live_view_survives_queue_replacement_without_refreshing_scores() -> None:
    """Later scoring observes changed state; previously enqueued values remain fixed."""

    async def check() -> None:
        """Observe replacement queues while preserving previously stored priorities."""
        other = make_frontier()
        own = Frontier("root", other.link_lookup)
        own.attach_scorer(await ContextScorer().bind_frontiers(own, other))
        first = own._admit((SearchNode("first", 1, 1),), admission_cost_limit=8)
        await own.enqueue(
            first, continuation_cost_limit=7, fixed_target_score_limit=None
        )
        added = other._admit((SearchNode("other", 1, 1),), admission_cost_limit=8)
        await other.enqueue(
            added, continuation_cost_limit=7, fixed_target_score_limit=None
        )
        second = own._admit((SearchNode("second", 1, 1),), admission_cost_limit=8)
        await own.enqueue(
            second, continuation_cost_limit=7, fixed_target_score_limit=None
        )
        other.trim_queue(0, continuation_cost_limit=7, fixed_target_score_limit=None)
        third = own._admit((SearchNode("third", 1, 1),), admission_cost_limit=8)
        await own.enqueue(
            third, continuation_cost_limit=7, fixed_target_score_limit=None
        )
        assert own.open == {"first": 0, "second": 1, "third": 0}

    asyncio.run(check())


class RecordingHeuristic:
    """Record fixed target words and lookup constraints without model dependencies."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, LinkLookupConstraints]] = []

    async def bind_target(
        self, target: str, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Record the target and traversal rules, then return an admissible zero estimate."""
        self.calls.append((target, constraints))

        async def estimate(words: Collection[str]) -> dict[str, float]:
            return {word: 0.0 for word in words}

        return CallableHeuristic(estimate, is_admissible=True, is_consistent=True)


def test_target_binding_and_public_validation() -> None:
    """Bind only active targets; avoid preparation for zero limits."""

    async def check() -> None:
        """Verify active target preparation and rejection of invalid public arguments."""
        heuristic = RecordingHeuristic()
        lookup = InMemoryLinkLookup(
            {"ice cream": (SearchLink("über"),)}, EdgeDirection.INCOMING
        )
        search = GeneralisedShortestPathSearch.one_way(
            AStarScorer(heuristic), link_lookup=lookup
        )
        result = await search.search("Ice Cream", "ÜBER")
        assert result is not None and result.start_path == ("ice cream", "über")
        assert len(heuristic.calls) == 1 and heuristic.calls[0][0] == "über"
        assert heuristic.calls[0][1].edge_direction is EdgeDirection.INCOMING
        heuristic.calls.clear()
        # A-star always uses its heuristic; uniform cost has its own scorer.
        assert isinstance(
            make_policy_scorer(heuristic, SearchPolicy(ordering="uniform_cost")),
            UniformCostScorer,
        )
        for weight in (0, -1, math.inf, math.nan):
            with pytest.raises(ValidationError):
                AStarScorer(heuristic, weight)
        lookup.bindings.clear()
        assert await search.search("s", "t", max_expansions=0) is None
        assert await search.search("s", "t", timeout_seconds=0) is None
        assert await search.search("SAME", "same", max_expansions=0) is not None
        assert not lookup.bindings
        with pytest.raises(ValidationError):
            await search.search("", "")
        with pytest.raises(ValidationError):
            await search.search("s", "s", max_expansions=-1)
        for timeout in (-1, math.nan):
            with pytest.raises(ValidationError):
                await search.search("s", "s", timeout_seconds=timeout)

    asyncio.run(check())


class DelayedReader(MemoryReader):
    """Find an immediate route and suspend on its remaining detour."""

    async def __call__(self, words: Collection[str]) -> LinkBatch:
        """Return an immediate solution before suspending reads of its remaining detour."""
        if "s" in words:
            return {"s": (SearchLink("t", 5), SearchLink("a"))}
        await asyncio.sleep(10)
        return {}


class DelayedLookup(InMemoryLinkLookup):
    """Inject suspended reads through the regular lookup binding interface."""

    def bind_constraints(self, rules: EdgeConstraints) -> DelayedReader:
        return DelayedReader(
            self, LinkLookupConstraints.from_rules(rules, self.direction)
        )


class DelayedScorer(StaticScorer):
    """Suspend when scoring a continuation admitted beside a complete route."""

    async def __call__(self, nodes: Collection[SearchNode]) -> Scores[SearchNode]:
        """Suspend scoring a detour after another admitted path has already completed a route."""
        if any(node.word == "a" for node in nodes):
            await asyncio.sleep(10)
        return await super().__call__(nodes)


def test_timeout_retains_incumbent_and_propagates_external_errors() -> None:
    """Published results survive later lookup/scoring expiry, with caller signals intact."""

    async def check() -> None:
        """Separate cooperative expiry from caller cancellation and provider failures."""
        observer = MagicMock()
        search = GeneralisedShortestPathSearch.one_way(
            StaticScorer(), link_lookup=DelayedLookup({}), solution_callback=observer
        )
        result = await search.search("s", "t", timeout_seconds=0.02)
        assert result is not None and result.cost == 5
        observer.assert_called_once_with()
        delayed = GeneralisedShortestPathSearch.one_way(
            DelayedScorer(),
            link_lookup=InMemoryLinkLookup(
                {"s": (SearchLink("t", 5), SearchLink("a"))}
            ),
        )
        assert await delayed.search("s", "t", timeout_seconds=0.02) is not None
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.02):
                await search.search("s", "t")
        with (
            patch.object(
                DelayedReader, "__call__", side_effect=TimeoutError("provider failed")
            ),
            pytest.raises(TimeoutError, match="provider failed"),
        ):
            await search.search("s", "t", timeout_seconds=1)

    asyncio.run(check())


def test_invalid_provider_values_fail_clearly() -> None:
    """NaN priorities and costs below the declared minimum cannot corrupt bounds."""

    async def check() -> None:
        """Reject invalid link costs and NaN priorities before they corrupt traversal."""
        frontier = make_frontier(StaticScorer({"root": math.nan}))
        with pytest.raises(ValueError, match="NaN"):
            await frontier.enqueue(
                (frontier.best_by_word["root"],),
                continuation_cost_limit=7,
                fixed_target_score_limit=None,
            )
        with pytest.raises(ValueError, match="MIN_EDGE_COST"):
            await GeneralisedShortestPathSearch.one_way(
                UniformCostScorer(),
                link_lookup=InMemoryLinkLookup({"s": (SearchLink("t", 0.5),)}),
            ).search("s", "t")

    asyncio.run(check())


class ExactHeuristic:
    """Use oracle distances in each reader's direction to test bound handling."""

    def __init__(self, distances: dict[EdgeDirection, NDArray[np.float64]]) -> None:
        """Retain independently computed shortest-path costs for each direction."""
        self.distances = distances

    async def bind_target(
        self, target: str, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Return exact remaining costs, including infinity for unreachable roots."""
        distances = self.distances[constraints.edge_direction]

        async def estimate(words: Collection[str]) -> dict[str, float]:
            """Read exact costs to this binding's fixed opposite root."""
            return {word: float(distances[int(word), int(target)]) for word in words}

        return CallableHeuristic(estimate, is_admissible=True, is_consistent=True)


@pytest.mark.parametrize("start_direction", list(EdgeDirection))
@pytest.mark.parametrize("target_direction", list(EdgeDirection))
def test_direction_aware_bounds_match_meeting_oracle(
    start_direction: EdgeDirection, target_direction: EdgeDirection
) -> None:
    """Exact root heuristics preserve meetings for all nine direction combinations.

    Some opposite roots are unreachable although a cheap meeting exists. Those
    infinite heuristic scores must remain usable for ordering when the reader
    relationship does not justify pruning them.
    """

    async def check() -> None:
        """Compare both batched and individual expansion against complete distances."""
        # Use weighted asymmetric edges so reversing or joining readers changes reachability.
        rng = np.random.default_rng(4139)
        edges = [
            (s, t) for s in range(7) for t in range(7) if s != t and rng.random() < 0.2
        ]
        weights = [float(rng.integers(1, 6)) for _ in edges]
        outgoing = {
            str(s): tuple(
                SearchLink(str(t), cost)
                for (a, t), cost in zip(edges, weights)
                if a == s
            )
            for s in range(7)
        }
        incoming = reverse_links(outgoing)
        union = {
            word: outgoing.get(word, ()) + incoming.get(word, ()) for word in outgoing
        }
        graphs = {
            EdgeDirection.OUTGOING: outgoing,
            EdgeDirection.INCOMING: incoming,
            EdgeDirection.BIDIRECTIONAL: union,
        }
        # Compute costs independently of the search queues and pruning decisions.
        distances: dict[EdgeDirection, NDArray[np.float64]] = {}
        for direction, graph in graphs.items():
            directed_edges = [
                (int(source), int(link.target))
                for source, links in graph.items()
                for link in links
            ]
            costs = [link.cost for links in graph.values() for link in links]
            distances[direction] = np.asarray(
                ig.Graph(n=7, edges=directed_edges, directed=True).distances(
                    weights=costs
                ),
                dtype=np.float64,
            )

        # All policies must retain the cheapest meeting, including asymmetric unions.
        for batch_size in (1, None):
            for selection in (
                FrontierSelection.LOWEST_SCORE,
                FrontierSelection.ALTERNATE,
                FrontierSelection.LEAST_WORK,
            ):
                search = GeneralisedShortestPathSearch(
                    AStarScorer(ExactHeuristic(distances)),
                    start_lookup=InMemoryLinkLookup(
                        graphs[start_direction], start_direction
                    ),
                    target_lookup=InMemoryLinkLookup(
                        graphs[target_direction], target_direction
                    ),
                    frontier_selection=selection,
                    batch_size=batch_size,
                    max_cost=math.inf,
                )
                for source in range(7):
                    for target in range(7):
                        expected = float(
                            np.min(
                                distances[start_direction][source]
                                + distances[target_direction][target]
                            )
                        )
                        result = await search.search(str(source), str(target))
                        assert (result is None) == math.isinf(expected)
                        if result is not None:
                            assert result.cost == expected

    asyncio.run(check())


def test_declared_total_bound_prunes_forward_reverse_continuations() -> None:
    """Use an admissible fixed-root score with two active frontiers, not just START."""

    async def check() -> None:
        """Reject an unreachable detour only when the scorer declares its guarantee."""
        graph = {
            "s": (SearchLink("t", 5), SearchLink("detour")),
            "detour": (SearchLink("end"),),
        }
        for declared in (False, True):
            outgoing = InMemoryLinkLookup(graph)
            incoming = InMemoryLinkLookup(reverse_links(graph), EdgeDirection.INCOMING)
            search = GeneralisedShortestPathSearch.directed(
                StaticScorer({"s": 0, "t": 0, "detour": 100}, total_bound=declared),
                outgoing,
                incoming,
            )
            result = await search.search("s", "t")
            assert result is not None and result.cost == 5
            assert ("detour" in outgoing.calls) == (not declared)

    asyncio.run(check())


def test_reverse_rule_inclusion_requires_matching_forms_and_contained_masks() -> None:
    """Direction compatibility alone cannot establish inclusion of legal steps."""
    broad = LinkLookupConstraints(edge_direction=EdgeDirection.BIDIRECTIONAL)
    narrow = LinkLookupConstraints(
        edge_direction=EdgeDirection.OUTGOING,
        available_pos=frozenset(tuple(broad.available_pos)[:1]),
        available_lexical_fields=frozenset(tuple(broad.available_lexical_fields)[:1]),
    )
    assert broad.permits_reverse_of(narrow)
    assert not narrow.permits_reverse_of(broad)
    assert not broad.permits_reverse_of(narrow.model_copy(update={"lemmatized": False}))
    assert not narrow.model_copy(
        update={"edge_direction": EdgeDirection.BIDIRECTIONAL}
    ).permits_reverse_of(broad)
    assert not broad.model_copy(
        update={"available_pos": frozenset()}
    ).permits_reverse_of(narrow)
    assert not broad.model_copy(
        update={"available_lexical_fields": frozenset()}
    ).permits_reverse_of(narrow)


def test_forced_admissibility_diagnostic_can_return_a_more_expensive_route() -> None:
    """The evaluation override must expose the quality risk of trusting learned bounds."""
    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.search_execution import (
        search_case,
    )

    async def check() -> None:
        """Delay a cheap branch until a longer incumbent makes the false bound prune it."""
        graph = ig.Graph(
            n=6, edges=[(0, 1), (1, 2), (2, 3), (3, 5), (0, 4), (4, 5)], directed=True
        )
        words = ["s", "a", "b", "c", "d", "t"]

        def estimate(sources: np.ndarray, target: int) -> np.ndarray:
            """Overestimate the cheap branch while preferring the longer branch."""
            return np.where(sources == 4, 10.0, 0.0)

        for assumed, expected in ((False, 2), (True, 4)):
            result = await search_case(
                graph,
                words,
                {word: index for index, word in enumerate(words)},
                0,
                5,
                estimate,
                100,
                GameMode.REGULAR,
                10,
                is_admissible=assumed,
            )
            assert result["success"]
            assert result["length"] == expected

    asyncio.run(check())


def test_assessment_distinguishes_proof_from_expansion_limit() -> None:
    """A returned route and an empty answer both need evidence before claiming exactness."""

    async def check() -> None:
        """Use a shorter route hidden behind a second expansion to distinguish the outcomes."""
        lookup = InMemoryLinkLookup(
            {"s": (SearchLink("t", 5), SearchLink("a")), "a": (SearchLink("t"),)}
        )
        engine = GeneralisedShortestPathSearch.one_way(
            UniformCostScorer(), link_lookup=lookup, max_cost=math.inf
        )

        # One expansion sees a legal route but cannot exclude the cheaper continuation.
        route, reason = await engine.assess("s", "t", max_expansions=1)
        assert route is not None and route.cost == 5
        assert reason == "expansion_limit"
        route, reason = await engine.assess("s", "t")
        assert route is not None and route.cost == 2
        assert reason in {"proved", "exhausted"}

        # The same missing path is unknown with no budget and unreachable after exhaustion.
        route, reason = await engine.assess("s", "isolated", max_expansions=0)
        assert route is None and reason == "expansion_limit"
        route, reason = await engine.assess("s", "isolated")
        assert route is None and reason == "exhausted"

    asyncio.run(check())


def test_assessment_retains_timeout_evidence_with_an_incumbent() -> None:
    """A legal route surviving expiry must not acquire an exact-distance label."""

    async def check() -> None:
        engine = GeneralisedShortestPathSearch.one_way(
            DelayedScorer(),
            link_lookup=InMemoryLinkLookup(
                {"s": (SearchLink("t", 5), SearchLink("a"))}
            ),
            max_cost=math.inf,
        )
        route, reason = await engine.assess("s", "t", timeout_seconds=0.02)
        assert route is not None and route.cost == 5
        assert reason == "timeout"
        route, reason = await engine.assess("s", "t", timeout_seconds=0)
        assert route is None and reason == "timeout"

    asyncio.run(check())
