"""Benchmark bounded bidirectional BFS directly on tagged adjacency arrays.

Regular search follows outgoing links from the source and incoming links from the
target. Whole BFS layers preserve shortest-route semantics. No filtered graph or
language embeddings are constructed. This comparator uses the same word-expansion
budget as the learned searches and reports failures explicitly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.features.graph.lookup import TaggedNeighbours
from search_agent.search.deep_learn.features.rules import allowed_tags


@dataclass(frozen=True)
class CompactResult:
    """Record one legal path and the work spent finding it.

    Attributes:
        path: Vertex IDs from source through target, or None within the budget.
        expansions: Total words read across both BFS directions.
        seconds: Query duration, including rule-mask construction.
    """

    path: tuple[int, ...] | None
    expansions: int
    seconds: float


def bidirectional_route(
    source: int,
    target: int,
    rules: EdgeConstraints,
    incoming: TaggedNeighbours,
    outgoing: TaggedNeighbours,
    budget: int = 500,
) -> CompactResult:
    """Expand complete layers, choosing the frontier with fewer stored relations."""
    started = time.perf_counter()
    if source == target:
        return CompactResult((source,), 0, time.perf_counter() - started)
    permitted = allowed_tags(rules)
    frontiers = ({source}, {target})
    parents: tuple[dict[int, int | None], dict[int, int | None]] = (
        {source: None},
        {target: None},
    )
    expansions = 0

    # The reverse lane stores next steps toward the target, enabling direct reconstruction.
    while all(frontiers) and expansions < budget:
        work = [
            sum(int(adjacency.offsets[v + 1] - adjacency.offsets[v]) for v in frontier)
            for adjacency, frontier in zip((outgoing, incoming), frontiers)
        ]
        lane = int(work[1] < work[0])
        adjacency = (outgoing, incoming)[lane]
        following: set[int] = set()
        for vertex in sorted(frontiers[lane]):
            if expansions >= budget:
                return CompactResult(None, expansions, time.perf_counter() - started)
            expansions += 1
            section = slice(adjacency.offsets[vertex], adjacency.offsets[vertex + 1])
            neighbours = adjacency.neighbours[section][
                permitted[adjacency.tags[section]]
            ]
            for neighbour in np.unique(neighbours):
                node = int(neighbour)
                if node in parents[lane]:
                    continue
                parents[lane][node] = vertex
                if node in parents[1 - lane]:
                    # At a first layer intersection, these parent chains form a shortest path.
                    left, right = [node], []
                    previous = parents[0][node]
                    while previous is not None:
                        left.append(previous)
                        previous = parents[0][previous]
                    following_node = parents[1][node]
                    while following_node is not None:
                        right.append(following_node)
                        following_node = parents[1][following_node]
                    path = tuple(reversed(left)) + tuple(right)
                    return CompactResult(
                        path, expansions, time.perf_counter() - started
                    )
                following.add(node)
        frontiers = (
            (following, frontiers[1]) if lane == 0 else (frontiers[0], following)
        )
    return CompactResult(None, expansions, time.perf_counter() - started)


def benchmark_compact(
    queries: Path, cases: dict[int, EdgeConstraints], tables: Path, output: Path
) -> None:
    """Assess fixed regular queries and retain exact-label checks in a separate report."""
    incoming, outgoing = [
        TaggedNeighbours(
            *[
                np.load(tables / "tagged" / f"{direction}_{name}.npy", mmap_mode="r")
                for name in ("offsets", "neighbours", "tags")
            ]
        )
        for direction in ("in", "out")
    ]
    population = (
        pl.read_parquet(queries)
        .filter(pl.col("mode") == "regular")
        .unique(["case", "source", "target"])
    )
    rows = []
    for query in population.iter_rows(named=True):
        result = bidirectional_route(
            query["source"], query["target"], cases[query["case"]], incoming, outgoing
        )
        length = len(result.path) - 1 if result.path else None
        if length is not None and length != query["exact"]:
            raise ValueError("Compact BFS disagrees with the exact reference label.")
        rows.append(
            {
                **query,
                "model": "compact-bidirectional",
                "success": result.path is not None,
                "length": length,
                "expansions": result.expansions,
                "seconds": result.seconds,
                # Query inputs carry another model's diagnostics. Record this algorithm's own values.
                "first_solution_seconds": result.seconds if result.path else None,
                "extra_moves": length - query["exact"] if length is not None else None,
                "scored_words": 0,
                "feature_seconds": 0.0,
                "inference_seconds": 0.0,
            }
        )
    pl.DataFrame(rows).write_parquet(output)
