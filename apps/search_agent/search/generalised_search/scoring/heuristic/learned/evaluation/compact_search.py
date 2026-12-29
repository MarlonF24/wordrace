"""Repeat regular searches with the compact graph to compare them with model results.

Use the same word pairs, game rules and known route costs as the saved report.
Collide asks for a shared destination, which this comparison does not measure.
"""

import asyncio
import time
from collections.abc import Collection
from pathlib import Path

import polars as pl
from search_agent.search.benchmark import (
    BenchmarkCase,
    BenchmarkReference,
    BenchmarkTelemetry,
    measure_query,
)
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
    MeetingResult,
)
from search_agent.search.generalised_search.algorithm import (
    GeneralisedShortestPathSearch,
)
from search_agent.search.generalised_search.frontier import BoundLinkLookup, LinkBatch
from search_agent.search.generalised_search.link_lookup.array_lookup import (
    ArrayGraph,
    ArrayLinkLookup,
)
from search_agent.search.graph.artifacts import GRAPH_TAGGED_DIRECTORY


class MeasuredLinkLookup:
    """Count reads through an otherwise unchanged direction-configured lookup."""

    def __init__(self, lookup: ArrayLinkLookup) -> None:
        """Start a query-local expansion counter over the supplied traversal direction."""
        self.lookup = lookup
        """Direction-configured array provider being measured."""
        self.expansions = 0
        """Number of source words requested since this query-local counter was created."""

    def estimate_work(self, words: Collection[str]) -> int:
        """Estimate inspected relations through the wrapped array provider, without changing counters."""
        return self.lookup.estimate_work(words)

    def bind_constraints(self, rules: EdgeConstraints) -> BoundLinkLookup:
        """Keep the original reader's constraints while measuring its batch sizes."""
        return BoundMeasuredLinkLookup(self, self.lookup.bind_constraints(rules))


class BoundMeasuredLinkLookup:
    """Count expanded words independently of returned edges or admitted children."""

    def __init__(self, owner: MeasuredLinkLookup, reader: BoundLinkLookup) -> None:
        """Share the query counter while retaining the reader and its fixed constraints."""
        self.owner, self.reader = owner, reader
        """owner: Query-local object accumulating the expansion count.

        reader: Original rule-bound reader to which batches are forwarded."""
        self.constraints = reader.constraints
        """Authoritative rules of the wrapped reader."""

    async def __call__(self, words: Collection[str]) -> LinkBatch:
        """Count requested source words, then forward the batch to the original reader."""
        self.owner.expansions += len(words)
        return await self.reader(words)


async def _benchmark_case(
    query: dict[str, int | float | str],
    cases: dict[int, LinkLookupConstraints],
    graph: ArrayGraph,
) -> dict[str, object]:
    """Measure one query with callbacks whose state cannot leak into another query."""
    rules = cases[int(query["case"])]
    # Select a traversal and its inverse over the same original relation labels.
    directions = {
        EdgeDirection.OUTGOING: (graph.outgoing, graph.incoming),
        EdgeDirection.INCOMING: (graph.incoming, graph.outgoing),
        EdgeDirection.BIDIRECTIONAL: (graph.bidirectional, graph.bidirectional),
    }
    outgoing, incoming = (
        MeasuredLinkLookup(lookup) for lookup in directions[rules.edge_direction]
    )
    first_solution: float | None = None
    started = time.perf_counter()

    def record_solution() -> None:
        """Record the first published answer rather than final completion time."""
        nonlocal first_solution
        first_solution = time.perf_counter() - started

    search = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
        outgoing,
        incoming,
        outgoing_work=outgoing.estimate_work,
        incoming_work=incoming.estimate_work,
        solution_callback=record_solution,
    )

    async def run(case: BenchmarkCase) -> MeetingResult | None:
        """Use the production engine with the evaluator's fixed resource allowance."""
        return await search.search(
            case.start,
            case.target,
            case.constraints,
            max_expansions=500,
            timeout_seconds=2,
        )

    def telemetry() -> BenchmarkTelemetry:
        return BenchmarkTelemetry(
            first_solution_seconds=first_solution,
            expansions=outgoing.expansions + incoming.expansions,
            scored_words=0,
            feature_seconds=0,
            inference_seconds=0,
        )

    reference = (
        BenchmarkReference(status="reachable", cost=float(query["exact"]))
        if float(query["exact"]) >= 0
        else BenchmarkReference(status="unreachable")
    )
    case = BenchmarkCase(
        identifier=f"{query['case']}:{query['source']}:{query['target']}",
        start=graph.outgoing.words[int(query["source"])],
        target=graph.outgoing.words[int(query["target"])],
        mode="regular",
        constraints=rules,
        reference=reference,
    )
    measured = await measure_query(
        case,
        run,
        algorithm="compact-bidirectional",
        telemetry=telemetry,
        max_expansions=500,
        timeout_seconds=2,
    )
    return {
        **query,
        "model": "compact-bidirectional",
        "success": measured.success,
        "length": measured.length,
        "expansions": measured.expansions,
        "seconds": measured.elapsed_seconds,
        "first_solution_seconds": measured.first_solution_seconds,
        "extra_moves": measured.extra_cost,
        "scored_words": 0,
        "feature_seconds": 0.0,
        "inference_seconds": 0.0,
        "error": measured.error,
        "status": measured.status,
        "max_expansions": measured.max_expansions,
        "timeout_seconds": measured.timeout_seconds,
    }


async def _benchmark(
    population: pl.DataFrame, cases: dict[int, LinkLookupConstraints], graph: ArrayGraph
) -> pl.DataFrame:
    """Retain additional report metadata while measuring each query through the common runner."""
    rows = [
        await _benchmark_case(query, cases, graph)
        for query in population.iter_rows(named=True)
    ]
    return pl.DataFrame(rows)


def benchmark_compact(
    queries: Path,
    cases: dict[int, LinkLookupConstraints],
    nodes: Path,
    tables: Path,
    output: Path,
) -> None:
    """Write one measurement for each distinct regular query to a Parquet file."""
    graph = ArrayGraph.load(nodes, tables / GRAPH_TAGGED_DIRECTORY)

    # A report has a row per model. The same query needs only one new measurement.
    population = (
        pl.read_parquet(queries)
        .filter(pl.col("mode") == "regular")
        .unique(["case", "source", "target"])
    )
    asyncio.run(_benchmark(population, cases, graph)).write_parquet(output)
