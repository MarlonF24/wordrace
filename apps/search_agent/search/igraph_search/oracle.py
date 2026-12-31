"""Check a search algorithm against the shortest routes allowed by the same game.

Build an igraph graph from the links that this game permits. A regular race
has a fixed target. In Collide, try every possible meeting word and count
the moves from both starting words together.
"""

from functools import lru_cache
from itertools import pairwise

import igraph as ig
import numpy as np
from search_agent.db import GameMode
from search_agent.search.benchmark import (
    BenchmarkCase,
    BenchmarkReference,
    SearchResult,
    result_paths,
)
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.generalised_search.link_lookup.array_lookup import ArrayGraph
from search_agent.search.graph.adjacency import allowed_tags

from .routes import collide_route, regular_route


class ArrayGraphOracle:
    """Find and check routes using the same saved words and links as the search under test."""

    def __init__(self, snapshot: ArrayGraph, cache_size: int) -> None:
        """Prepare to check benchmark cases against a fixed dictionary.

        Args:
            snapshot: The same words and links the algorithm under test sees.
            cache_size: Number of recent rule combinations to keep in memory.
        """
        self.snapshot = snapshot
        self.snapshot_id = snapshot.identity.snapshot_id
        self._graph = lru_cache(maxsize=cache_size)(self._build_graph)

    def _build_graph(self, rules: EdgeConstraints) -> ig.Graph:
        """Keep a move when at least one mention of its word satisfies all the rules."""
        # Two mentions of the same word can differ in section or part of speech.
        # Test each mention before combining repeated links into a single move.
        (adjacency,) = self.snapshot.outgoing.adjacencies
        permitted = allowed_tags(rules)[adjacency.tags]
        sources = np.repeat(
            np.arange(len(self.snapshot.outgoing.words)), np.diff(adjacency.offsets)
        )
        edges = np.column_stack((sources[permitted], adjacency.neighbours[permitted]))
        graph = ig.Graph(
            n=len(self.snapshot.outgoing.words), edges=edges, directed=True
        )
        graph.simplify(multiple=True, loops=True)

        return graph

    async def search(self, case: BenchmarkCase) -> SearchResult | None:
        """Return the shortest route, or None for unknown words or no legal route."""
        # Unknown words are outside this snapshot, independently of live DB coverage.
        lookup = self.snapshot.outgoing
        source, target = (
            lookup.word_ids.get(case.start),
            lookup.word_ids.get(case.target),
        )
        if source is None or target is None:
            return None
        graph = self._graph(case.constraints)
        words = lookup.words

        # The benchmark and the API use the same move counts and tie breaking.
        if case.mode == GameMode.COLLIDE:
            return collide_route(graph, words, source, target)
        return regular_route(graph, words, source, target)

    async def reference(self, case: BenchmarkCase) -> BenchmarkReference:
        """Report whether a route exists and how many moves the best route needs."""
        # A word missing from the saved graph leaves the answer unknown.
        words = self.snapshot.outgoing.word_ids
        if case.start not in words or case.target not in words:
            return BenchmarkReference(snapshot_id=self.snapshot_id)

        # When both words are present, an exhaustive search can establish that
        # the game rules leave no route between them.
        result = await self.search(case)
        if result is None:
            return BenchmarkReference(
                status="unreachable", snapshot_id=self.snapshot_id
            )

        # Each path includes its starting word, which costs no move.
        return BenchmarkReference(
            status="reachable",
            cost=result.distance,
            snapshot_id=self.snapshot_id,
        )

    async def validate(self, case: BenchmarkCase, result: SearchResult) -> bool:
        """Check every returned move against the same snapshot's outgoing legal links."""
        paths = result_paths(result)
        sources = {word for path in paths for word in path[:-1]}
        links = await self.snapshot.outgoing.bind_constraints(case.constraints)(sources)
        return all(
            right in {edge.target for edge in links.get(left, ())}
            for path in paths
            for left, right in pairwise(path)
        )
