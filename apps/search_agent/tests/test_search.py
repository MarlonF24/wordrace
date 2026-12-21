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

from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.serving.predictor import CostPredictor
from search_agent.search.igraph_search import IgraphSearch
from search_agent.search.scoring import (
    AStarScorer,
    NodeScores,
    PredictedCostHeuristic,
    Scorer,
    SearchNode,
    TargetBoundScorer,
    WordEmbeddingSimilarityHeuristic,
)
from search_agent.search.search import (
    CollideShortestPathSearch,
    ExpansionBudgetExhausted,
    Frontier,
    LinkReader,
    NodePair,
    RegularShortestPathSearch,
    SearchEdge,
    get_links,
    make_budgeted_link_reader,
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
    def is_regular_lower_bound(self) -> bool:
        """Return the explicit bound declaration used by the test."""
        return self._is_lower_bound


class SearchInvariantTests(unittest.IsolatedAsyncioTestCase):
    """Verify frontier invariants on small deterministic weighted graphs."""

    async def test_public_searches_normalize_words_before_lookup(self) -> None:
        """Both modes pass lowercase keys to readers while preserving compound words."""
        # A mixed-case request must resolve to the same vertices as stored links.
        graph = {"ice cream": (SearchEdge("über"),), "über": ()}
        for search_type in (RegularShortestPathSearch, CollideShortestPathSearch):
            lookup = AsyncMock(return_value=graph)
            search = search_type(StaticQueueScorer({}), link_lookup=lookup)
            operation = (
                search.search_collide
                if isinstance(search, CollideShortestPathSearch)
                else search.search_regular
            )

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
            for operation in (search.search_regular, search.search_collide):
                result = await operation("Ice Cream", "ÜBER")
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
        search = RegularShortestPathSearch.best_first_search(
            scorer=scorer,
            max_cost=8.0,
        )
        target = SearchNode("target", 0.0, 0)
        node_scorer = await self.bind_static_target(scorer, target)

        # The expensive shared node reaches the target first; the detour then
        # replaces and re-expands it to produce the final cheaper target path.
        solutions = [
            solution
            async for solution in search._regular_solutions(
                SearchNode("start", 0.0, 0),
                target.word,
                make_budgeted_link_reader(self.make_reader(graph), 100),
                node_scorer,
            )
        ]

        self.assertEqual([solution.cost for solution in solutions], [6.0, 3.0])
        result = solutions[-1]
        self.assertEqual(result.path, ("start", "detour", "shared", "target"))
        self.assertEqual(result.cost, 3.0)
        self.assertEqual(result.depth, 3)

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
        search = RegularShortestPathSearch.best_first_search(
            scorer=scorer,
            max_cost=8.0,
        )
        target = SearchNode("target", 0.0, 0)

        result = await search._run_search(
            search._regular_solutions(
                SearchNode("start", 0.0, 0),
                target.word,
                make_budgeted_link_reader(self.make_reader(graph, calls), 100),
                await self.bind_static_target(scorer, target),
            )
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual((result.cost, result.depth), (7.0, 1))
        self.assertEqual(calls, ["start"])

        exact_calls: list[str] = []
        exact_limit = await search._run_search(
            search._regular_solutions(
                SearchNode("start", 0.0, 0),
                "exact-limit",
                make_budgeted_link_reader(self.make_reader(graph, exact_calls), 100),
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
        regular = RegularShortestPathSearch(scorer, batch_size=None)
        collide = CollideShortestPathSearch(
            scorer, batch_size=None, alternate_lanes=True
        )
        # A partial final batch can discover a solution and must still be admitted.
        for budget in (0, 1, 2, 3):
            regular_calls: list[str] = []
            result = await regular._run_search(
                regular._regular_solutions(
                    SearchNode("start", 0, 0),
                    "meeting",
                    make_budgeted_link_reader(
                        self.make_reader(graph, regular_calls), budget
                    ),
                    await self.bind_static_target(scorer, SearchNode("meeting", 0, 0)),
                )
            )
            self.assertLessEqual(len(regular_calls), budget)
            self.assertEqual(result is not None, budget >= 2)

            # Both lanes debit the same local counter rather than receiving separate budgets.
            collide_calls: list[str] = []
            roots = NodePair(SearchNode("start", 0, 0), SearchNode("goal", 0, 0))
            result = await collide._run_search(
                collide._collide_solutions(
                    roots,
                    make_budgeted_link_reader(
                        self.make_reader(graph, collide_calls), budget
                    ),
                    await self.bind_static_target(scorer, roots.target),
                    await self.bind_static_target(scorer, roots.start),
                )
            )
            self.assertLessEqual(len(collide_calls), budget)
            self.assertEqual(result is not None, budget >= 3)

        # Zero-budget public operations avoid both database sessions and model preparation.
        with patch("search_agent.search.search.ASYNC_SESSION_MAKER") as sessions:
            self.assertIsNone(
                await regular.search_regular("start", "meeting", max_expansions=0)
            )
            self.assertIsNone(
                await collide.search_collide("start", "goal", max_expansions=0)
            )
            self.assertIsNotNone(
                await regular.search_regular("start", "start", max_expansions=0)
            )
            self.assertIsNotNone(
                await collide.search_collide("start", "start", max_expansions=0)
            )
            self.assertIsNone(
                await regular.search_regular("start", "meeting", timeout_seconds=0)
            )
            self.assertIsNone(
                await collide.search_collide("start", "goal", timeout_seconds=0)
            )
            sessions.assert_not_called()

    async def test_exhausted_reader_rejects_all_later_calls(self) -> None:
        """The final partial batch is returned, then repeated calls raise without reading."""
        lookup = AsyncMock(return_value={"first": (SearchEdge("child"),)})
        reader = make_budgeted_link_reader(lookup, 1)
        self.assertEqual(
            await reader(("first", "second")), {"first": (SearchEdge("child"),)}
        )
        for words in (("third",), ("first",), ()):
            with self.assertRaises(ExpansionBudgetExhausted):
                await reader(words)
        lookup.assert_awaited_once_with(("first",))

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
        algorithm = RegularShortestPathSearch(
            scorer, link_lookup=lookup, solution_found_callback=regular_observer
        )
        collide = CollideShortestPathSearch(
            scorer, link_lookup=lookup, solution_observer=collide_observer
        )
        for operation, observer in (
            (algorithm.search_regular, regular_observer),
            (collide.search_collide, collide_observer),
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
            for operation in (algorithm.search_regular, collide.search_collide):
                result = await operation("start", "goal", timeout_seconds=0.02)
                self.assertIsNotNone(result)
                assert result is not None
                self.assertEqual(result.start_path, ("start", "goal"))

        # An outer library timeout must not be mistaken for this operation's own limit.
        with self.assertRaises(TimeoutError):
            async with asyncio.timeout(0.02):
                await algorithm.search_regular("start", "goal")

        # Lookup failures must propagate even when they use the same exception as a timer.
        async def failing_lookup(words, *, session, edge_constraints):
            """Find a route, then fail while searching for an improvement."""
            if "start" in words:
                return {"start": (SearchEdge("goal", 5), SearchEdge("detour"))}
            raise TimeoutError("lookup failed")

        failing = RegularShortestPathSearch(scorer, link_lookup=failing_lookup)
        with self.assertRaisesRegex(TimeoutError, "lookup failed"):
            await failing.search_regular("start", "goal", timeout_seconds=1)

    async def test_expansion_reads_a_popped_batch_at_once(self) -> None:
        """One link-reader call serves every node in a popped batch."""
        batches: list[tuple[str, ...]] = []

        async def read_links(
            words: Sequence[str],
        ) -> dict[str, tuple[SearchEdge, ...]]:
            word_batch = tuple(words)
            batches.append(word_batch)
            return {word: (SearchEdge(f"{word}-child"),) for word in word_batch}

        children = await RegularShortestPathSearch._expand_batch(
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
        search = CollideShortestPathSearch.best_first_search(
            scorer=scorer,
            max_cost=10.0,
        )
        solutions = [
            solution
            async for solution in search._collide_solutions(
                roots,
                make_budgeted_link_reader(self.make_reader(graph), 100),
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
        search = RegularShortestPathSearch.best_first_search(scorer, max_cost=8.0)
        target = SearchNode("target", 0.0, 0)

        result = await search._run_search(
            search._regular_solutions(
                SearchNode("start", 0.0, 0),
                target.word,
                make_budgeted_link_reader(self.make_reader(graph, calls), 100),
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
            search = RegularShortestPathSearch.best_first_search(
                scorer=scorer,
                max_cost=8.0,
            )
            calls: list[str] = []
            target = SearchNode("target", 0.0, 0)
            result = await search._run_search(
                search._regular_solutions(
                    SearchNode("start", 0.0, 0),
                    target.word,
                    make_budgeted_link_reader(self.make_reader(graph, calls), 100),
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
            ).is_regular_lower_bound
        )
        self.assertFalse(
            AStarScorer(WordEmbeddingSimilarityHeuristic()).is_regular_lower_bound
        )
        self.assertTrue(
            AStarScorer(
                WordEmbeddingSimilarityHeuristic(is_admissible=True)
            ).is_regular_lower_bound
        )

    async def test_negative_expansion_budget_is_rejected(self) -> None:
        """The algorithm rejects invalid budgets before calling a reader."""
        scorer = StaticQueueScorer({})
        search = RegularShortestPathSearch(scorer)
        reader = AsyncMock()
        with self.assertRaises(ValueError):
            await search._run_search(
                search._regular_solutions(
                    SearchNode("start", 0, 0),
                    "target",
                    make_budgeted_link_reader(reader, -1),
                    await self.bind_static_target(scorer, SearchNode("target", 0, 0)),
                )
            )
        reader.assert_not_awaited()
        for timeout in (-1, math.nan):
            with self.assertRaises(ValueError):
                await search.search_regular("start", "start", timeout_seconds=timeout)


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
