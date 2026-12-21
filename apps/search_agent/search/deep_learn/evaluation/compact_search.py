"""Benchmark shared bidirectional uniform-cost search against exact route labels.

Traversal, budgets, BFS ordering, meeting detection and timeouts live in
search.search. This module measures that engine through saved graph arrays.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.search.array_graph import ArrayGraph, ArrayLinkLookup
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.search import (
    GeneralisedShortestPathSearch,
    LinkBatch,
)


@dataclass
class MeasuredLookup:
    """Count expanded words without changing neighbour reads or work estimates.

    Attributes:
        lookup: Neighbour provider whose behaviour is measured.
        expansions: Total words requested from this direction during one query.
    """

    lookup: ArrayLinkLookup
    expansions: int = 0

    def estimate_work(self, words: Collection[str]) -> int:
        """Preserve the provider's relation count used for lane selection."""
        return self.lookup.estimate_work(words)

    async def __call__(
        self,
        source_words: Collection[str],
        /,
        *,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> LinkBatch:
        """Count requests after the engine has applied its shared expansion budget."""
        self.expansions += len(source_words)
        return await self.lookup(
            source_words, session=session, edge_constraints=edge_constraints
        )


async def _benchmark(
    population: pl.DataFrame,
    cases: dict[int, EdgeConstraints],
    graph: ArrayGraph,
) -> pl.DataFrame:
    """Run fixed regular queries serially and reject disagreement with exact costs."""
    rows = []
    for query in population.iter_rows(named=True):
        outgoing, incoming = (
            MeasuredLookup(graph.outgoing),
            MeasuredLookup(graph.incoming),
        )
        search = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
            outgoing,
            incoming,
            outgoing_work=outgoing.estimate_work,
            incoming_work=incoming.estimate_work,
        )
        started = time.perf_counter()
        result = await search.search(
            graph.outgoing.words[query["source"]],
            graph.outgoing.words[query["target"]],
            cases[query["case"]],
            max_expansions=500,
            timeout_seconds=2.0,
        )
        elapsed = time.perf_counter() - started
        length = len(result.regular_result().start_path) - 1 if result else None

        # Independently check shortest-path correctness, rather than only path discovery.
        if length is not None and (query["exact"] < 0 or length < query["exact"]):
            raise ValueError(
                "Uniform-cost result contradicts the exact reference label."
            )
        rows.append(
            {
                **query,
                "model": "compact-bidirectional",
                "success": result is not None,
                "length": length,
                "expansions": outgoing.expansions + incoming.expansions,
                "seconds": elapsed,
                "first_solution_seconds": elapsed if result else None,
                "extra_moves": length - query["exact"] if length is not None else None,
                "scored_words": 0,
                "feature_seconds": 0.0,
                "inference_seconds": 0.0,
            }
        )
    return pl.DataFrame(rows)


def benchmark_compact(
    queries: Path,
    cases: dict[int, EdgeConstraints],
    nodes: Path,
    tables: Path,
    output: Path,
) -> None:
    """Assess fixed pairs through public search with shared vertex IDs in nodes/tables.

    Output uses the route evaluator's per-query schema. No language model or
    filtered graph is constructed. Both directories must belong to one export.
    """
    graph = ArrayGraph.load(nodes, tables / "tagged")
    population = (
        pl.read_parquet(queries)
        .filter(pl.col("mode") == "regular")
        .unique(["case", "source", "target"])
    )
    asyncio.run(_benchmark(population, cases, graph)).write_parquet(output)
