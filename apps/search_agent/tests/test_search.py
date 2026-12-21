"""Synthetic tests for weighted regular and collide frontier behavior."""

from __future__ import annotations

import math
import unittest
from collections.abc import Collection, Sequence
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import igraph as ig
import numpy as np
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.search.contracts import EdgeConstraints, SearchAlgorithms
from search_agent.search.deep_learn.serving.predictor import CostPredictor
from search_agent.search.igraph_search import IgraphSearch
from search_agent.search.scoring import (
    AStarScorer,
    BreadthFirstScorer,
    NodeScores,
    PredictedCostHeuristic,
    Scorer,
    SearchNode,
    TargetBoundScorer,
    UniformCostScorer,
    WordEmbeddingSimilarityHeuristic,
)
from search_agent.search.search import (
    Frontier,
    FrontierSelection,
    GeneralisedShortestPathSearch,
    LinkReader,
    NodePair,
    SearchEdge,
    get_links,
)


class StaticQueueScorer(Scorer):
    """Assign deterministic word queue scores without database access."""

    def __init__(
        self,
        queue_scores: dict[str, float],
        *,
        is_lower_bound: bool = False,
    ) -> None:
        """Store queue scores and their regular-search bound declaration."""
        self.queue_scores = queue_scores
        self._is_lower_bound = is_lower_bound

    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Return scoring independent of the session, settings, and target."""
        del target, session, edge_constraints

        async def score_nodes(
            nodes: Collection[SearchNode],
        ) -> NodeScores:
            return {node: self.queue_scores.get(node.word, node.cost) for node in nodes}

        return score_nodes

    @property
    def is_goal_cost_lower_bound(self) -> bool:
        """Return the explicit bound declaration used by the test."""
        return self._is_lower_bound


class MemoryLinkLookup:
    """Supply one graph direction and record words expanded by the public search.

    Attributes:
        graph: Traversal neighbours for each word in this direction.
        calls: Words whose neighbours were requested, including repeat requests.
    """

    def __init__(self, graph: dict[str, tuple[SearchEdge, ...]]) -> None:
        """Bind deterministic synthetic neighbours without database access."""
        self.graph = graph
        self.calls: list[str] = []

    def estimate_work(self, words: Collection[str]) -> int:
        """Count the relations the reader would inspect."""
        return sum(len(self.graph.get(word, ())) for word in words)

    async def __call__(self, words, *, session, edge_constraints):
        """Record expansion requests and return this direction's neighbours."""
        self.calls.extend(words)
        return {word: self.graph.get(word, ()) for word in words}


class SearchInvariantTests(unittest.IsolatedAsyncioTestCase):
    """Verify frontier invariants on small deterministic weighted graphs."""

    @staticmethod
    def stationary_target_solutions(
        search, start, target, reader, scorer, max_expansions=1000
    ):
        """Prepare two roots for tests that inspect successive one-way improvements."""
        roots = NodePair(start, SearchNode(target, 0, 0))
        return search._meeting_solutions(
            roots, reader, reader, scorer, scorer, max_expansions
        )

    async def test_bidirectional_paths_match_exact_labels_across_batch_sizes(
        self,
    ) -> None:
        """Directed cycles, unreachable pairs and uneven layers retain shortest paths."""
        random = np.random.default_rng(42)
        for _ in range(4):
            edges = [
                (source, target)
                for source in range(8)
                for target in range(8)
                if source != target and random.random() < 0.2
            ]
            oracle = ig.Graph(n=8, edges=edges, directed=True)
            costs = {
                (source, target): float(random.integers(1, 7))
                for source, target in edges
            }
            oracle.es["weight"] = [costs[edge] for edge in edges]
            exact = oracle.distances(weights="weight")
            outgoing = MemoryLinkLookup(
                {
                    str(v): tuple(
                        SearchEdge(str(n), costs[v, n])
                        for n in oracle.neighbors(v, mode="out")
                    )
                    for v in range(8)
                }
            )
            incoming = MemoryLinkLookup(
                {
                    str(v): tuple(
                        SearchEdge(str(n), costs[n, v])
                        for n in oracle.neighbors(v, mode="in")
                    )
                    for v in range(8)
                }
            )

            # Chunking must change neither reachability nor minimum route length.
            for batch_size in (1, 2, 20, None):
                search = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
                    outgoing,
                    incoming,
                    batch_size=batch_size,
                    outgoing_work=outgoing.estimate_work,
                    incoming_work=incoming.estimate_work,
                )
                for source in range(8):
                    for target in range(8):
                        result = await search.search(str(source), str(target))
                        self.assertEqual(
                            result is not None, math.isfinite(exact[source][target])
                        )
                        if result is not None:
                            self.assertEqual(
                                result.cost,
                                exact[source][target],
                            )
                            self.assertTrue(
                                all(
                                    oracle.are_adjacent(int(left), int(right))
                                    for left, right in zip(
                                        result.regular_result().start_path,
                                        result.regular_result().start_path[1:],
                                    )
                                )
                            )

    async def test_two_frontier_constructor_and_factories_share_one_traversal(
        self,
    ) -> None:
        """BFS is ordinary configuration, while directed and Collide keep their own results."""
        outgoing = MemoryLinkLookup({"s": (SearchEdge("a"),), "a": (SearchEdge("t"),)})
        incoming = MemoryLinkLookup({"t": (SearchEdge("a"),), "a": (SearchEdge("s"),)})
        explicit = GeneralisedShortestPathSearch(
            UniformCostScorer(),
            stop_when_either_lane_exhausted=True,
            start_lookup=outgoing,
            target_lookup=incoming,
            frontier_selection=FrontierSelection.LEAST_WORK,
            start_work=outgoing.estimate_work,
            target_work=incoming.estimate_work,
        )
        preset = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
            outgoing, incoming
        )
        directed = GeneralisedShortestPathSearch.directed(
            StaticQueueScorer({}), outgoing, incoming
        )
        for search in (
            explicit,
            preset,
            directed,
            GeneralisedShortestPathSearch.one_way(
                StaticQueueScorer({}), link_lookup=outgoing
            ),
        ):
            result = await search.search("s", "t")
            assert result is not None
            self.assertEqual(result.regular_result().start_path, ("s", "a", "t"))

        # Both Collide lanes follow outgoing links and retain their original root order.
        collide = GeneralisedShortestPathSearch.collide(
            BreadthFirstScorer(), link_lookup=outgoing
        )
        meeting = await collide.search("s", "a")
        assert meeting is not None
        self.assertEqual(
            (meeting.start_path, meeting.target_path), (("s", "a"), ("a",))
        )

        # The same directed traversal supports weighted costs when BFS layers are disabled.
        weighted_outgoing = MemoryLinkLookup(
            {"s": (SearchEdge("t", 5), SearchEdge("a")), "a": (SearchEdge("t"),)}
        )
        weighted_incoming = MemoryLinkLookup(
            {"t": (SearchEdge("s", 5), SearchEdge("a")), "a": (SearchEdge("s"),)}
        )
        weighted = GeneralisedShortestPathSearch.directed(
            StaticQueueScorer({"a": 10}), weighted_outgoing, weighted_incoming
        )
        result = await weighted.search("s", "t")
        assert result is not None
        self.assertEqual(result.regular_result().start_path, ("s", "a", "t"))

    async def test_solution_limit_counts_improvements_and_uniform_cost_keeps_searching(
        self,
    ) -> None:
        """The first meeting can be expensive even with uniform-cost node ordering."""
        outgoing = MemoryLinkLookup(
            {"s": (SearchEdge("t", 10), SearchEdge("a")), "a": (SearchEdge("t"),)}
        )
        incoming = MemoryLinkLookup(
            {"t": (SearchEdge("s", 10), SearchEdge("a")), "a": (SearchEdge("s"),)}
        )
        for limit, expected_cost in ((1, 10), (2, 2), (None, 2)):
            search = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
                outgoing,
                incoming,
                outgoing_work=outgoing.estimate_work,
                incoming_work=incoming.estimate_work,
                max_solutions=limit,
            )
            result = await search.search("s", "t")
            assert result is not None
            self.assertEqual(result.cost, expected_cost)
        self.assertTrue(UniformCostScorer().is_path_cost_lower_bound)
        self.assertFalse(BreadthFirstScorer().is_path_cost_lower_bound)

    async def test_bidirectional_uniform_cost_shares_budget_and_supports_weights(
        self,
    ) -> None:
        """Finite budgets retain legal incumbents, while completion finds the cheapest route."""
        graph = {
            "s": (SearchEdge("a"), SearchEdge("b")),
            "a": (SearchEdge("c"),),
            "b": (SearchEdge("y"),),
            "c": tuple(SearchEdge(w) for w in ["x", *[f"dead{i}" for i in range(10)]]),
            "x": (SearchEdge("t"),),
            "y": (SearchEdge("t"),),
        }
        reverse: dict[str, tuple[SearchEdge, ...]] = {}
        for source, edges in graph.items():
            for edge in edges:
                reverse[edge.target] = (
                    *reverse.get(edge.target, ()),
                    SearchEdge(source, edge.cost),
                )
        outgoing, incoming = MemoryLinkLookup(graph), MemoryLinkLookup(reverse)
        search = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
            outgoing,
            incoming,
            outgoing_work=outgoing.estimate_work,
            incoming_work=incoming.estimate_work,
        )

        # All directions debit the same cap, including an exhausted partial layer.
        result = None
        for budget in range(9):
            outgoing.calls.clear()
            incoming.calls.clear()
            result = await search.search("S", "T", max_expansions=budget)
            self.assertLessEqual(len(outgoing.calls) + len(incoming.calls), budget)
            if result is not None:
                self.assertIn(result.cost, (3, 4))
        completed = await search.search("s", "t")
        assert completed is not None
        self.assertEqual(completed.regular_result().start_path, ("s", "b", "y", "t"))

        # The cost ceiling is exclusive and uniform-cost search supports weighted edges.
        limited = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
            outgoing,
            incoming,
            max_cost=3,
            outgoing_work=outgoing.estimate_work,
            incoming_work=incoming.estimate_work,
        )
        self.assertIsNone(await limited.search("s", "t"))
        weighted = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
            MemoryLinkLookup({"s": (SearchEdge("t", 2),)}),
            MemoryLinkLookup({"t": (SearchEdge("s", 2),)}),
        )
        weighted_result = await weighted.search("s", "t")
        assert weighted_result is not None
        self.assertEqual(weighted_result.cost, 2)

        # A per-lane cap can exhaust the start queue before the reverse lane
        # discovers a feasible split meeting. It does not prove unreachability.
        forward = MemoryLinkLookup(
            {
                "s": (SearchEdge("a"),),
                "a": (SearchEdge("b"),),
                "b": (SearchEdge("c"),),
                "c": (SearchEdge("t"),),
            }
        )
        backward = MemoryLinkLookup(
            {
                "t": (SearchEdge("c"),),
                "c": (SearchEdge("b"),),
                "b": (SearchEdge("a"),),
                "a": (SearchEdge("s"),),
            }
        )
        capped = GeneralisedShortestPathSearch(
            UniformCostScorer(),
            start_lookup=forward,
            target_lookup=backward,
            frontier_selection=FrontierSelection.LEAST_WORK,
            max_cost=math.inf,
            max_lane_cost=3,
            stop_when_either_lane_exhausted=True,
        )
        split = await capped.search("s", "t")
        assert split is not None
        self.assertEqual(split.cost, 4)

        same = await search.search("Same", "SAME", max_expansions=0)
        assert same is not None
        self.assertEqual(same.regular_result().start_path, ("same",))

    async def test_public_searches_normalize_words_before_lookup(self) -> None:
        """Both modes pass lowercase keys to readers while preserving compound words."""
        # A mixed-case request must resolve to the same vertices as stored links.
        graph = {"ice cream": (SearchEdge("über"),), "über": ()}
        for search_type in (
            GeneralisedShortestPathSearch.one_way,
            GeneralisedShortestPathSearch.collide,
        ):
            lookup = AsyncMock(return_value=graph)
            search = search_type(StaticQueueScorer({}), link_lookup=lookup)
            operation = search.search

            # Inspect the injected reader rather than depending on a live database.
            with patch("search_agent.search.search.ASYNC_SESSION_MAKER") as sessions:
                result = await operation("Ice Cream", "ÜBER")
                self.assertIsNotNone(result)
                assert result is not None
                self.assertEqual(result.start_path, ("ice cream", "über"))
                for call in lookup.await_args_list:
                    self.assertTrue(all(word in graph for word in call.args[0]))

                # Reject empty endpoints before the identical-word shortcut or DB access.
                sessions.reset_mock()
                with self.assertRaises(ValidationError):
                    await operation("", "")
                sessions.assert_not_called()

    async def test_exact_lookup_boundaries_normalize_words_and_matrix_axes(
        self,
    ) -> None:
        """Exact search and its helpers use the same word identity as learned search."""
        # Keep graph loading out of this check while exercising actual igraph operations.
        graph = ig.Graph(n=2, edges=[(0, 1)], directed=True)
        search = IgraphSearch()
        words = {"ice cream": 0, "über": 1}
        with (
            patch.object(search, "_get_graph", return_value=graph),
            patch.object(search, "_word_to_id", words),
            patch.object(search, "_id_to_word", {0: "ice cream", 1: "über"}),
        ):
            algorithms = SearchAlgorithms(search.search_regular, search.search_collide)
            for operation in (algorithms.regular, algorithms.collide):
                result = await operation("Ice Cream", "ÜBER", EdgeConstraints())
                self.assertIsNotNone(result)
                assert result is not None
                self.assertEqual(result.start_path, ("ice cream", "über"))
            self.assertEqual(search.out_neighbors("ICE CREAM"), ("über",))

            # Normalization preserves axis order and duplicate words in each batch.
            np.testing.assert_array_equal(
                search.distance_matrix(["ÜBER", "Ice Cream", "ICE CREAM"], ("ÜBER",)),
                [[0], [1], [1]],
            )

    async def test_database_links_are_normalized_before_deduplication(self) -> None:
        """Raw surface variants resolve to the lowercase dictionary vertex."""
        # Reproduce display-oriented raw targets that differ only by case.
        session = AsyncMock(spec=AsyncSession)
        db_result = MagicMock()
        db_result.tuples.return_value = (
            (
                "source",
                {
                    "w": {
                        "glosses": {
                            "NOUN": ("Having", "having", "Related"),
                        }
                    }
                },
            ),
        )
        session.execute.return_value = db_result

        # The database adapter establishes canonical vertex identity.
        links = await get_links(
            {"source"},
            session,
            EdgeConstraints(lemmatized=False),
        )

        # Case variants collapse before sorted SearchEdge construction.
        self.assertEqual(
            links,
            {
                "source": (
                    SearchEdge("having"),
                    SearchEdge("related"),
                )
            },
        )

    @staticmethod
    def make_reader(
        graph: dict[str, tuple[SearchEdge, ...]],
        calls: list[str] | None = None,
    ) -> LinkReader:
        """Build an unbudgeted in-memory reader so tests exercise the algorithm's limit."""

        async def read_links(words: Sequence[str]) -> dict[str, tuple[SearchEdge, ...]]:
            if calls is not None:
                calls.extend(words)
            return {word: graph.get(word, ()) for word in words}

        return read_links

    async def bind_static_target(
        self,
        scorer: StaticQueueScorer,
        target: SearchNode,
    ):
        """Bind a static scorer through the production preparation API."""
        return await scorer.bind_target(target, AsyncSession(), EdgeConstraints())

    async def test_late_cheaper_route_requeues_and_propagates(self) -> None:
        """A cheaper version of an expanded word must improve its descendants."""
        graph = {
            "start": (SearchEdge("shared", 5.0), SearchEdge("detour", 1.0)),
            "shared": (SearchEdge("target", 1.0),),
            "detour": (SearchEdge("shared", 1.0),),
        }
        scorer = StaticQueueScorer({"shared": 0.0, "detour": 10.0})
        search = GeneralisedShortestPathSearch.one_way(
            scorer=scorer,
            max_cost=8.0,
        )
        target = SearchNode("target", 0.0, 0)
        node_scorer = await self.bind_static_target(scorer, target)

        # The expensive shared node reaches the target first; the detour then
        # replaces and re-expands it to produce the final cheaper target path.
        solutions = [
            solution
            async for solution in self.stationary_target_solutions(
                search,
                SearchNode("start", 0.0, 0),
                target.word,
                self.make_reader(graph),
                node_scorer,
            )
        ]

        self.assertEqual([solution.cost for solution in solutions], [6.0, 3.0])
        result = solutions[-1]
        self.assertEqual(result.start.path, ("start", "detour", "shared", "target"))
        self.assertEqual(result.cost, 3.0)
        self.assertEqual(result.start.depth, 3)

    async def test_frontier_updates_a_queued_word_in_place(self) -> None:
        """OPEN contains only the cheapest queued version of each word."""
        # Infinite scores remain valid when they are ordering-only.
        scorer = StaticQueueScorer({"word": math.inf})
        node_scorer = await self.bind_static_target(
            scorer,
            SearchNode("target", 0.0, 0),
        )
        root = SearchNode("root", 0.0, 0)
        frontier = Frontier(root)
        cost_threshold = 8.0

        expensive = frontier.admit((SearchNode("word", 5.0, 1, root),), cost_threshold)
        await frontier.enqueue(
            expensive,
            node_scorer,
            cost_threshold=cost_threshold,
        )
        cheaper = SearchNode("word", 2.0, 2, root)
        admitted = frontier.admit((cheaper,), cost_threshold)
        await frontier.enqueue(
            admitted,
            node_scorer,
            cost_threshold=cost_threshold,
        )

        self.assertEqual(len(frontier._open), 1)
        self.assertEqual(
            frontier.pop_batch(1, cost_threshold=cost_threshold),
            (cheaper,),
        )
        self.assertFalse(frontier)

    async def test_max_cost_is_an_exclusive_solution_limit(self) -> None:
        """A result below max_cost is valid while equality is rejected."""
        calls: list[str] = []
        graph = {
            "start": (
                SearchEdge("target", 7.0),
                SearchEdge("exact-limit", 8.0),
            ),
            "target": (SearchEdge("beyond"),),
        }
        scorer = StaticQueueScorer({})
        search = GeneralisedShortestPathSearch.one_way(
            scorer=scorer,
            max_cost=8.0,
        )
        target = SearchNode("target", 0.0, 0)

        result = await search._run_search(
            self.stationary_target_solutions(
                search,
                SearchNode("start", 0.0, 0),
                target.word,
                self.make_reader(graph, calls),
                await self.bind_static_target(scorer, target),
            )
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual((result.cost, result.start.depth), (7.0, 1))
        self.assertEqual(calls, ["start"])

        exact_calls: list[str] = []
        exact_limit = await search._run_search(
            self.stationary_target_solutions(
                search,
                SearchNode("start", 0.0, 0),
                "exact-limit",
                self.make_reader(graph, exact_calls),
                await self.bind_static_target(
                    scorer, SearchNode("exact-limit", 0.0, 0)
                ),
            )
        )
        self.assertIsNone(exact_limit)
        self.assertEqual(exact_calls, ["start"])

    async def test_algorithms_own_shared_budgets_and_keep_last_batch_solutions(
        self,
    ) -> None:
        """Plain readers never see excess words, including across both Collide lanes."""
        graph = {
            "start": (SearchEdge("a"), SearchEdge("b"), SearchEdge("c")),
            "a": (SearchEdge("meeting"),),
            "goal": (SearchEdge("meeting"),),
        }
        scorer = StaticQueueScorer({})
        regular = GeneralisedShortestPathSearch.one_way(scorer, batch_size=None)
        collide = GeneralisedShortestPathSearch.collide(
            scorer, batch_size=None, alternate_lanes=True
        )
        # A partial final batch can discover a solution and must still be admitted.
        for budget in (0, 1, 2, 3):
            regular_calls: list[str] = []
            result = await regular._run_search(
                self.stationary_target_solutions(
                    regular,
                    SearchNode("start", 0, 0),
                    "meeting",
                    self.make_reader(graph, regular_calls),
                    await self.bind_static_target(scorer, SearchNode("meeting", 0, 0)),
                    max_expansions=budget,
                )
            )
            self.assertLessEqual(len(regular_calls), budget)
            self.assertEqual(result is not None, budget >= 2)

            # Both lanes debit the same local counter rather than receiving separate budgets.
            collide_calls: list[str] = []
            roots = NodePair(SearchNode("start", 0, 0), SearchNode("goal", 0, 0))
            reader = self.make_reader(graph, collide_calls)
            result = await collide._run_search(
                collide._meeting_solutions(
                    roots,
                    reader,
                    reader,
                    await self.bind_static_target(scorer, roots.target),
                    await self.bind_static_target(scorer, roots.start),
                    max_expansions=budget,
                )
            )
            self.assertLessEqual(len(collide_calls), budget)
            self.assertEqual(result is not None, budget >= 3)

        # Zero-budget public operations avoid both database sessions and model preparation.
        with patch("search_agent.search.search.ASYNC_SESSION_MAKER") as sessions:
            self.assertIsNone(
                await regular.search("start", "meeting", max_expansions=0)
            )
            self.assertIsNone(await collide.search("start", "goal", max_expansions=0))
            self.assertIsNotNone(
                await regular.search("start", "start", max_expansions=0)
            )
            self.assertIsNotNone(
                await collide.search("start", "start", max_expansions=0)
            )
            self.assertIsNone(
                await regular.search("start", "meeting", timeout_seconds=0)
            )
            self.assertIsNone(await collide.search("start", "goal", timeout_seconds=0))
            sessions.assert_not_called()

    async def test_timeout_preserves_incumbent_and_external_cancellation_propagates(
        self,
    ) -> None:
        """A blocked later read retains the known route; cancellation remains the caller's signal."""
        import asyncio

        scorer = StaticQueueScorer({})

        async def lookup(words, *, session, edge_constraints):
            """Find one route immediately, then wait while exploring a possible improvement."""
            if "start" in words:
                return {"start": (SearchEdge("goal", 5), SearchEdge("detour"))}
            await asyncio.sleep(10)
            return {}

        # Reporting a retained route must notify the observer exactly once in either mode.
        regular_observer, collide_observer = MagicMock(), MagicMock()
        algorithm = GeneralisedShortestPathSearch.one_way(
            scorer, link_lookup=lookup, solution_observer=regular_observer
        )
        collide = GeneralisedShortestPathSearch.collide(
            scorer, link_lookup=lookup, solution_observer=collide_observer
        )
        for operation, observer in (
            (algorithm.search, regular_observer),
            (collide.search, collide_observer),
        ):
            result = await operation("start", "goal", timeout_seconds=0.02)
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.start_path, ("start", "goal"))
            observer.assert_called_once_with()

        # A solution must reach the runner before scoring other children can time out.
        async def delayed_score(nodes: Collection[SearchNode]) -> NodeScores:
            """Block when scoring a continuation admitted alongside the target route."""
            if any(node.word == "detour" for node in nodes):
                await asyncio.sleep(10)
            return {node: node.cost for node in nodes}

        with patch.object(scorer, "bind_target", return_value=delayed_score):
            for operation in (algorithm.search, collide.search):
                result = await operation("start", "goal", timeout_seconds=0.02)
                self.assertIsNotNone(result)
                assert result is not None
                self.assertEqual(result.start_path, ("start", "goal"))

        # An outer library timeout must not be mistaken for this operation's own limit.
        with self.assertRaises(TimeoutError):
            async with asyncio.timeout(0.02):
                await algorithm.search("start", "goal")

        # Lookup failures must propagate even when they use the same exception as a timer.
        async def failing_lookup(words, *, session, edge_constraints):
            """Find a route, then fail while searching for an improvement."""
            if "start" in words:
                return {"start": (SearchEdge("goal", 5), SearchEdge("detour"))}
            raise TimeoutError("lookup failed")

        failing = GeneralisedShortestPathSearch.one_way(
            scorer, link_lookup=failing_lookup
        )
        with self.assertRaisesRegex(TimeoutError, "lookup failed"):
            await failing.search("start", "goal", timeout_seconds=1)

    async def test_expansion_reads_a_popped_batch_at_once(self) -> None:
        """One link-reader call serves every node in a popped batch."""
        batches: list[tuple[str, ...]] = []

        async def read_links(
            words: Sequence[str],
        ) -> dict[str, tuple[SearchEdge, ...]]:
            word_batch = tuple(words)
            batches.append(word_batch)
            return {word: (SearchEdge(f"{word}-child"),) for word in word_batch}

        children = await GeneralisedShortestPathSearch._expand_batch(
            (SearchNode("first", 0.0, 0), SearchNode("second", 0.0, 0)),
            read_links,
        )

        self.assertEqual(batches, [("first", "second")])
        self.assertEqual(
            [child.word for child in children],
            ["first-child", "second-child"],
        )

    async def test_collide_replaces_an_expensive_collision(self) -> None:
        """Fixed-root collide search retains the cheapest discovered meeting."""
        graph = {
            "start": (SearchEdge("early", 5.0), SearchEdge("left", 1.0)),
            "target": (SearchEdge("early", 4.0), SearchEdge("right", 1.0)),
            "left": (SearchEdge("meeting", 1.0),),
            "right": (SearchEdge("meeting", 1.0),),
        }
        queue_scores = {
            "start": 0.0,
            "target": 0.0,
            "early": 0.0,
            "left": 10.0,
            "right": 10.0,
            "meeting": 20.0,
        }
        roots = NodePair(
            SearchNode("start", 0.0, 0),
            SearchNode("target", 0.0, 0),
        )

        # Even a regular-search lower-bound declaration cannot turn queue scores
        # toward the opposite root into common-descendant solution bounds.
        scorer = StaticQueueScorer(queue_scores, is_lower_bound=True)
        search = GeneralisedShortestPathSearch.collide(
            scorer=scorer,
            max_cost=6.0,
        )
        reader = self.make_reader(graph)
        solutions = [
            solution
            async for solution in search._meeting_solutions(
                roots,
                reader,
                reader,
                await self.bind_static_target(scorer, roots.target),
                await self.bind_static_target(scorer, roots.start),
            )
        ]

        self.assertEqual([solution.cost for solution in solutions], [9.0, 4.0])
        solution = solutions[-1]
        self.assertEqual(solution.cost, 4.0)
        self.assertEqual(solution.start.word, "meeting")
        self.assertEqual(solution.target.word, "meeting")

    async def test_beam_trim_retains_best_eligible_open_entries(self) -> None:
        """Beam trimming selects K eligible words from the exact OPEN set."""
        root = SearchNode("root", 0.0, 0)
        frontier = Frontier(root)
        cost_threshold = 8.0

        async def prefer_expensive_nodes(
            nodes: Collection[SearchNode],
        ) -> NodeScores:
            return {node: -node.cost for node in nodes}

        first = frontier.admit((SearchNode("requeued", 5.0, 1, root),), cost_threshold)
        await frontier.enqueue(
            first,
            prefer_expensive_nodes,
            cost_threshold=cost_threshold,
        )
        replacement = SearchNode("requeued", 2.0, 2, root)
        other = SearchNode("other", 1.0, 1, root)
        over_bound = SearchNode("over-bound", 6.0, 1, root)
        admitted = frontier.admit(
            (replacement, other, over_bound),
            cost_threshold,
        )
        await frontier.enqueue(
            admitted,
            prefer_expensive_nodes,
            cost_threshold=cost_threshold,
        )

        frontier.trim_queue(None, cost_threshold=cost_threshold)
        self.assertEqual(len(frontier._open), 3)

        frontier.trim_queue(2, cost_threshold=4.0)
        self.assertEqual(
            frontier.pop_batch(None, cost_threshold=cost_threshold),
            (replacement, other),
        )

    async def test_admissible_score_at_max_cost_is_pruned(self) -> None:
        """A lower bound equal to the exclusive limit cannot produce a result."""
        calls: list[str] = []
        graph = {
            "start": (SearchEdge("boundary", 1.0),),
            "boundary": (SearchEdge("target", 7.0),),
        }
        scorer = StaticQueueScorer(
            {"boundary": 8.0},
            is_lower_bound=True,
        )
        search = GeneralisedShortestPathSearch.one_way(scorer, max_cost=8.0)
        target = SearchNode("target", 0.0, 0)

        result = await search._run_search(
            self.stationary_target_solutions(
                search,
                SearchNode("start", 0.0, 0),
                target.word,
                self.make_reader(graph, calls),
                await self.bind_static_target(scorer, target),
            )
        )

        self.assertIsNone(result)
        self.assertEqual(calls, ["start"])

    async def test_only_declared_regular_bounds_gate_priorities(self) -> None:
        """An incumbent queue score cutoff requires an admissible scorer."""
        graph = {
            "start": (SearchEdge("target", 5.0), SearchEdge("detour", 1.0)),
            "detour": (SearchEdge("tail", 1.0),),
        }
        expansion_calls: dict[bool, list[str]] = {}

        # A declared lower bound may drop the queue score-five detour after finding
        # an equal-cost incumbent; an ordering-only scorer keeps exploring it.
        for is_lower_bound in (True, False):
            scorer = StaticQueueScorer(
                {"detour": 5.0, "tail": 5.0},
                is_lower_bound=is_lower_bound,
            )
            search = GeneralisedShortestPathSearch.one_way(
                scorer=scorer,
                max_cost=8.0,
            )
            calls: list[str] = []
            target = SearchNode("target", 0.0, 0)
            result = await search._run_search(
                self.stationary_target_solutions(
                    search,
                    SearchNode("start", 0.0, 0),
                    target.word,
                    self.make_reader(graph, calls),
                    await self.bind_static_target(scorer, target),
                )
            )
            self.assertIsNotNone(result)
            expansion_calls[is_lower_bound] = calls

        self.assertEqual(expansion_calls[True], ["start"])
        self.assertEqual(expansion_calls[False], ["start", "detour", "tail"])

        # Production learned and embedding heuristics remain conservative unless
        # a caller explicitly establishes admissibility.
        self.assertFalse(
            AStarScorer(
                PredictedCostHeuristic(AsyncMock(spec=CostPredictor))
            ).is_goal_cost_lower_bound
        )
        self.assertFalse(
            AStarScorer(WordEmbeddingSimilarityHeuristic()).is_goal_cost_lower_bound
        )
        self.assertTrue(
            AStarScorer(
                WordEmbeddingSimilarityHeuristic(is_admissible=True)
            ).is_goal_cost_lower_bound
        )

    async def test_negative_expansion_budget_is_rejected(self) -> None:
        """The algorithm rejects invalid budgets before calling a reader."""
        scorer = StaticQueueScorer({})
        search = GeneralisedShortestPathSearch.one_way(scorer)
        reader = AsyncMock()
        search = GeneralisedShortestPathSearch.one_way(scorer, link_lookup=reader)
        with self.assertRaises(ValueError):
            await search.search("start", "target", max_expansions=-1)
        reader.assert_not_awaited()
        for timeout in (-1, math.nan):
            with self.assertRaises(ValueError):
                await search.search("start", "start", timeout_seconds=timeout)


def test_benchmark_csv_restores_typed_results_and_rejects_invalid_modes(
    tmp_path: Path,
) -> None:
    """CSV preserves nullable values, JSON paths and literal strings without casts."""
    from dataclasses import replace

    import pytest
    from pydantic import ValidationError

    from search_agent.search.benchmark import (
        BenchmarkResult,
        read_benchmark_results,
        write_csv,
    )

    # Include commas and Unicode in path words to exercise the owned CSV/JSON format.
    result = BenchmarkResult(
        stage="screening",
        mode="regular",
        profile="test",
        algorithm="uniform",
        max_cost=8,
        lemmatized=True,
        lexical_fields="",
        available_pos="NOUN",
        start_word="a,b",
        target_word="café",
        status="success",
        start_path=("a,b", "café"),
        target_path=None,
        start_links=1,
        target_links=None,
        combined_links=1,
        exact_cost=1,
        optimality=1,
        duration_ms=0.25,
        error=None,
    )
    path = tmp_path / "results.csv"
    write_csv(
        [result, replace(result, status="error", start_path=None, error="failed")], path
    )
    assert read_benchmark_results(path) == [
        result,
        replace(result, status="error", start_path=None, error="failed"),
    ]

    # Malformed external values must fail validation rather than be hidden by casts.
    path.write_text(path.read_text().replace('"regular"', '"invalid"'))
    with pytest.raises(ValidationError):
        read_benchmark_results(path)


if __name__ == "__main__":
    unittest.main()
