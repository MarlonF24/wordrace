"""Repeat regular searches with the compact graph to compare them with model results.

Use the same word pairs, game rules and known route costs as the saved report.
Collide asks for a shared destination, which this comparison does not measure.
"""

import asyncio
import time
from collections.abc import Collection
from pathlib import Path

import polars as pl
from search_agent.db import GameMode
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

from .report_tables import read_route_queries, route_measurements


class MeasuredLinkLookup:
    """Count how many words one side of the search reads links for."""

    def __init__(self, lookup: ArrayLinkLookup) -> None:
        """Start the count at zero for this query and direction."""
        self.lookup = lookup
        """Reader for the links this side can follow."""
        self.expansions = 0
        """Number of words requested, including those with no outgoing links."""

    def estimate_work(self, words: Collection[str]) -> int:
        """Estimate how many links the reader would inspect without counting them as work already done."""
        return self.lookup.estimate_work(words)

    def bind_constraints(self, rules: EdgeConstraints) -> BoundLinkLookup:
        """Keep the original reader's constraints while measuring its batch sizes."""
        return BoundMeasuredLinkLookup(self, self.lookup.bind_constraints(rules))


class BoundMeasuredLinkLookup:
    """Count each word once per request, regardless of how many links it supplies."""

    def __init__(self, owner: MeasuredLinkLookup, reader: BoundLinkLookup) -> None:
        """Share the counter for one side of the current search.

        Args:
            owner: Accumulates the number of words requested on this side.
            reader: Reads links under the rules chosen for this query.
        """
        self.owner = owner
        self.reader = reader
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
    """Repeat a recorded query with the same limits and no learned model.

    Args:
        query: A regular search from queries.parquet, including the IDs of
            both words, the rule case, known distance and search limits.
        cases: Rules for each case number in the report.
        graph: Dictionary with the same word IDs as the original search.

    Returns:
        The input row with a new algorithm name, timings, counts and outcome.
    """
    # A comparison is meaningful only if both searches had the same opportunity
    # to find a route. Use these values both to run search and to label the row.
    max_expansions = int(query["max_expansions"])
    timeout_seconds = float(query["timeout_seconds"])
    rules = cases[int(query["case"])]

    # The second side traces the first side's legal steps backward.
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
        """Record when the search first had a route, even if it later improved it."""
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
        """Run the regular search for this recorded case.

        Args:
            case: Starting words and rules recovered from the original report.

        Returns:
            The best meeting within the recorded limits, or None if none was found.
        """
        return await search.search(
            case.start,
            case.target,
            case.constraints,
            max_expansions=max_expansions,
            timeout_seconds=timeout_seconds,
        )

    def telemetry() -> BenchmarkTelemetry:
        """Count work on both sides. Uniform cost search makes no model predictions."""
        return BenchmarkTelemetry(
            first_solution_seconds=first_solution,
            expansions=outgoing.expansions + incoming.expansions,
            scored_words=0,
            feature_seconds=0,
            inference_seconds=0,
        )

    # The report uses a negative distance for pairs with no legal route.
    distance = float(query["exact"])
    reference = (
        BenchmarkReference(status="reachable", cost=distance)
        if distance >= 0
        else BenchmarkReference(status="unreachable")
    )
    case = BenchmarkCase(
        identifier=f"{query['case']}:{query['source']}:{query['target']}",
        start=graph.outgoing.words[int(query["source"])],
        target=graph.outgoing.words[int(query["target"])],
        mode=GameMode.REGULAR,
        constraints=rules,
        reference=reference,
    )
    measured = await measure_query(
        case,
        run,
        algorithm="compact-bidirectional",
        telemetry=telemetry,
        max_expansions=max_expansions,
        timeout_seconds=timeout_seconds,
    )
    # Preserve the original pair and rule labels, replacing the model's measurements.
    return {**query, "model": measured.algorithm, **route_measurements(measured)}


async def _benchmark(
    population: pl.DataFrame, cases: dict[int, LinkLookupConstraints], graph: ArrayGraph
) -> pl.DataFrame:
    """Measure one regular search at a time so the timings do not overlap.

    Args:
        population: Unique combinations of words, rules and limits.
        cases: Rules keyed by the case number in each row.
        graph: Dictionary shared by the recorded and repeated searches.

    Returns:
        A table containing one measurement for each input row.
    """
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
    """Compare regular search on the compact graph with a saved model report.

    Args:
        queries: The report's queries.parquet file, including search limits.
        cases: Rules indexed by the report's case numbers.
        nodes: The word list used when creating the report.
        tables: Directory containing the tagged links for those words.
        output: Parquet file to write. An existing file is replaced.

    Repeated models share one comparison only when the words, rules and
    both search limits match. Collide rows are excluded.

    Raises:
        ValueError: A game mode is unknown or there are no Regular searches.
    """
    # Different models can repeat a query. Preserve separate runs for different limits.
    population = (
        read_route_queries(queries)
        .filter(pl.col("mode") == GameMode.REGULAR.value)
        .unique(["case", "source", "target", "max_expansions", "timeout_seconds"])
    )
    # Load the graph only once we know the report contains searches we can repeat.
    if population.is_empty():
        raise ValueError(f"No Regular searches to compare in {queries}.")
    graph = ArrayGraph.load(nodes, tables / GRAPH_TAGGED_DIRECTORY)
    asyncio.run(_benchmark(population, cases, graph)).write_parquet(output)
