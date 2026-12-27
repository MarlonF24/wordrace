"""Compute exact benchmark references from the same tagged arrays as a candidate."""

import math
from itertools import pairwise
from typing import cast

import igraph as ig
from search_agent.search.benchmark import (
    BenchmarkCase,
    BenchmarkReference,
    SearchResult,
    result_paths,
)
from search_agent.search.contracts import (
    CollideSearchResult,
    EdgeConstraints,
    RegularSearchResult,
)
from search_agent.search.generalised_search.link_lookup.array_lookup import ArrayGraph


class ArrayGraphOracle:
    """Calculate exact routes with igraph over the candidate array snapshot's edges."""

    def __init__(self, snapshot: ArrayGraph, cache_size: int) -> None:
        """Retain one snapshot and bound memory used by cached rule-filtered graphs."""
        self.snapshot = snapshot
        """Shared graph arrays from which exact rule-filtered references are constructed."""
        self.cache_size = cache_size
        """Maximum number of rule-filtered igraph copies retained in memory."""
        self.graphs: dict[EdgeConstraints, ig.Graph] = {}
        """Cached rule-filtered graphs indexed by their complete edge constraints."""
        identity = snapshot.identity
        self.snapshot_id = f"{identity.nodes_sha256}:{identity.edges_sha256}"
        """Node and edge content digests identifying the reference graph."""

    def _graph(self, rules: EdgeConstraints) -> ig.Graph:
        """Filter joint relation tags before collapsing repeated endpoint pairs."""
        import igraph as ig
        import numpy as np
        from search_agent.search.graph.adjacency import allowed_tags

        cached = self.graphs.get(rules)
        if cached is not None:
            return cached
        adjacency = self.snapshot.outgoing.adjacencies[0]
        permitted = allowed_tags(rules)[adjacency.tags]
        sources = np.repeat(
            np.arange(len(self.snapshot.outgoing.words)), np.diff(adjacency.offsets)
        )
        edges = np.column_stack((sources[permitted], adjacency.neighbours[permitted]))
        graph = ig.Graph(
            n=len(self.snapshot.outgoing.words), edges=edges, directed=True
        )
        graph.simplify(multiple=True, loops=True)
        if len(self.graphs) >= self.cache_size:
            del self.graphs[next(iter(self.graphs))]
        self.graphs[rules] = graph
        return graph

    async def search(self, case: BenchmarkCase) -> SearchResult | None:
        """Find a shortest regular route or minimum combined Collide meeting."""
        import numpy as np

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

        # Exact Collide costs minimize the sum of two forward distances to a meeting.
        if case.mode == "collide":
            distances = np.asarray(
                graph.distances(source=[source, target], mode="out"), dtype=np.float64
            )
            combined = distances.sum(axis=0)
            meeting = int(combined.argmin())
            if not math.isfinite(float(combined[meeting])):
                return None
            start_path = cast(
                list[list[int]], graph.get_shortest_paths(source, to=meeting)
            )[0]
            target_path = cast(
                list[list[int]], graph.get_shortest_paths(target, to=meeting)
            )[0]
            return CollideSearchResult(
                start_path=tuple(words[v] for v in start_path),
                target_path=tuple(words[v] for v in target_path),
            )

        # Check reachability before asking igraph for paths, avoiding an unreachable warning.
        if not math.isfinite(
            float(graph.distances(source=[source], target=[target], mode="out")[0][0])
        ):
            return None
        path = cast(list[list[int]], graph.get_shortest_paths(source, to=target))[0]
        return RegularSearchResult(start_path=tuple(words[v] for v in path))

    async def reference(self, case: BenchmarkCase) -> BenchmarkReference:
        """Distinguish unknown vocabulary from exact unreachability inside the snapshot."""
        words = self.snapshot.outgoing.word_ids
        if case.start not in words or case.target not in words:
            return BenchmarkReference(snapshot_id=self.snapshot_id)
        result = await self.search(case)
        if result is None:
            return BenchmarkReference(
                status="unreachable", snapshot_id=self.snapshot_id
            )
        return BenchmarkReference(
            status="reachable",
            cost=sum(len(path) - 1 for path in result_paths(result)),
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
