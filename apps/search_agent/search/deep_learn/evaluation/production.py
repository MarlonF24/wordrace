"""Measure one serving bundle on the production CPU with read-only live database queries.

Run this entry point in a separate resource-limited container. It compares normal
learned serving with saved-link alternatives, validates returned links, samples
graph snapshot parity and records search latency. It does not publish a model or
modify the running application. HTTP transport is outside the measured operation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Collection
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
)
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import ASYNC_ENGINE, ASYNC_SESSION_MAKER
from search_agent.search.contracts import (
    CollideSearchResult,
    EdgeConstraints,
    RegularSearchResult,
)
from search_agent.search.deep_learn.evaluation.compact_search import bidirectional_route
from search_agent.search.deep_learn.features.graph.lookup import TaggedNeighbours
from search_agent.search.deep_learn.features.rules import allowed_tags
from search_agent.search.deep_learn.serving.config import ServingManifest
from search_agent.search.deep_learn.serving.predictor import LearnedCostPredictor
from search_agent.search.learned_search import build_learned_search
from search_agent.search.scoring import UniformCostScorer
from search_agent.search.search import CollideShortestPathSearch, SearchEdge, get_links

logger = logging.getLogger(__name__)


class ProductionCase(BaseModel):
    """Describe one frozen validation query used for the production resource check.

    Attributes:
        start: Source dictionary word.
        target: Fixed destination or second Collide root.
        mode: Directed destination search or two outgoing routes to a common word.
        constraints: Dictionary fields, contextual POS and word-form selection.
        exact: Offline exact cost, with -1 for unreachable pairs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    start: str
    target: str
    mode: Literal["regular", "collide"]
    constraints: EdgeConstraints
    exact: float


class QueryMeasurement(ProductionCase):
    """Record one outcome, retaining failures in latency and success statistics.

    Attributes:
        elapsed_seconds: Execution time after admission to the process.
        response_seconds: Execution time plus the wait for the concurrency limit.
        length: Total moves in returned paths, or None when no route was returned.
        extra_moves: Returned moves minus the offline exact minimum, or None for
            an unsuccessful or reference-unreachable query. Interpret this against
            the snapshot whose parity is checked by the report.
        success: A complete route was returned. Optimality is separate.
        legal: Every returned move passed live-database validation. True also
            represents no returned path, with success distinguishing that case.
        error: Exception class name when execution failed, otherwise None.
        result: Complete word paths, or None when no route was returned.
    """

    elapsed_seconds: float
    response_seconds: float
    length: int | None
    extra_moves: float | None
    success: bool
    legal: bool
    error: str | None
    result: RegularSearchResult | CollideSearchResult | None


class ProductionReport(BaseModel):
    """Summarize startup, query outcomes and snapshot agreement on one host.

    Attributes:
        load_seconds: Time to validate and load the serving package.
        method: Implementation selected for this execution.
        concurrency: Maximum admitted queries sharing this process.
        expansions: Maximum expanded words per query, summed across lanes.
        timeout_seconds: Cooperative traversal limit, or None for compact BFS.
        batch_seconds: Time to execute the complete batch, excluding validation.
        queries: Timed outcomes including failed and timed-out operations.
        snapshot_mismatches: Sampled source/rule sets differing from the live database.
        peak_rss_mib: Peak resident process memory in this execution.
        cgroup_peak_mib: Container's charged memory peak, including file pages,
            when Linux exposes this counter. One MiB is 1024 squared bytes.
        validation_pass: Input parity and legal-result checks passed without infrastructure errors.
            Search success rates still require separate quality interpretation.
    """

    load_seconds: float
    method: str
    concurrency: int
    expansions: int
    timeout_seconds: float | None
    batch_seconds: float = 0
    queries: list[QueryMeasurement] = Field(default_factory=list)
    snapshot_mismatches: int = 0
    peak_rss_mib: float = 0
    cgroup_peak_mib: float | None = None
    validation_pass: bool = False


class ProductionSettings(BaseSettings):
    """Locate a bundle, fixed queries and the resource-check report.

    Attributes:
        manifest: Checksummed serving manifest for one fitted model and its policies.
        cases: JSON array of ProductionCase objects, selected before this check.
        output: JSON report path, including any query failure or snapshot mismatch.
        expansions: Maximum expanded words per query across both lanes.
        seconds: Cooperative traversal timeout passed to the public search method.
            Target preparation and synchronous work can increase elapsed_seconds.
            The search returns its best result when its own traversal timeout expires.
        method: Compare live DB links, saved links with DB embeddings, compact
            regular BFS, or model-free Collide with saved links. Compact regular
            BFS uses the expansion limit and has no wall-time cutoff.
        concurrency: Maximum admitted operations sharing one process and CPU budget.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    manifest: Path
    cases: Path
    output: Path
    expansions: NonNegativeInt = 256
    seconds: NonNegativeFloat = 3
    method: Literal[
        "learned-database", "learned-snapshot", "compact", "collide-snapshot"
    ] = "learned-database"
    concurrency: PositiveInt = 1


class SnapshotLinks:
    """Read outgoing or incoming links from one rule-independent saved dictionary.

    Arrays are mapped from disk. A request selects allowed joint field/POS/form
    tags before repeated destination IDs are collapsed. No filtered graph is built.

    Attributes:
        words: Dictionary key at each exported vertex ID.
        word_ids: Exported vertex ID indexed by dictionary key.
        incoming: Grouped predecessor IDs and relation tags for each vertex.
        outgoing: Grouped successor IDs and relation tags for each vertex.
    """

    def __init__(self, directory: Path) -> None:
        """Load node identities and map the two adjacency directions without a model."""
        nodes = pl.read_parquet(directory / "nodes.parquet").sort("node_id")
        self.words = nodes["word"].to_list()
        self.word_ids = dict(zip(self.words, range(len(self.words))))
        self.incoming, self.outgoing = (
            TaggedNeighbours(
                *(
                    np.load(
                        directory / "tables" / "tagged" / f"{direction}_{name}.npy",
                        mmap_mode="r",
                    )
                    for name in ("offsets", "neighbours", "tags")
                )
            )
            for direction in ("in", "out")
        )

    def successors(self, word: str, rules: EdgeConstraints) -> tuple[SearchEdge, ...]:
        """Return unique legal destinations in the same lexical order as get_links."""
        vertex = self.word_ids.get(word)
        if vertex is None:
            return ()
        section = slice(
            self.outgoing.offsets[vertex], self.outgoing.offsets[vertex + 1]
        )
        selected = self.outgoing.neighbours[section][
            allowed_tags(rules)[self.outgoing.tags[section]]
        ]
        return tuple(
            SearchEdge(word) for word in sorted({self.words[int(v)] for v in selected})
        )

    async def __call__(
        self,
        source_words: Collection[str],
        /,
        *,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> dict[str, tuple[SearchEdge, ...]]:
        """Supply the existing search engine's lookup interface without querying session."""
        return {word: self.successors(word, edge_constraints) for word in source_words}


type ProductionOperation = Callable[
    [ProductionCase], Awaitable[RegularSearchResult | CollideSearchResult | None]
]


async def measure_query(
    case: ProductionCase,
    operation: ProductionOperation,
    admission: asyncio.Semaphore,
    submitted: float,
) -> QueryMeasurement:
    """Time admission and execution separately, preserving infrastructure failures."""
    async with admission:
        started = time.perf_counter()
        result, error = None, None
        try:
            result = await operation(case)
        except Exception as exception:
            error = type(exception).__name__
            logger.exception(
                "Production benchmark query failed for %s search", case.mode
            )
        finished = time.perf_counter()

    # A returned route is successful independently of whether it is shortest.
    length = None
    if result is not None:
        length = len(result.start_path) - 1
        if isinstance(result, CollideSearchResult):
            length += len(result.target_path) - 1
    return QueryMeasurement(
        **case.model_dump(),
        elapsed_seconds=finished - started,
        response_seconds=finished - submitted,
        length=length,
        extra_moves=length - case.exact
        if length is not None and case.exact >= 0
        else None,
        success=result is not None,
        legal=True,
        error=error,
        result=result,
    )


async def measure(settings: ProductionSettings) -> None:
    """Load one bundle, execute legal live queries and record process memory/latency."""
    started = time.perf_counter()
    snapshot = SnapshotLinks(settings.manifest.parent)
    cases = [
        ProductionCase.model_validate(case)
        for case in json.loads(settings.cases.read_text())
    ]

    # Construct one chosen implementation, with identical learned weights in both link tests.
    match settings.method:
        case "compact":
            if any(case.mode != "regular" for case in cases):
                raise ValueError(
                    "Compact bidirectional BFS supports regular queries only."
                )

            async def compact_operation(
                case: ProductionCase,
            ) -> RegularSearchResult | None:
                """Read both saved adjacency directions and reconstruct a minimum-move route."""
                result = bidirectional_route(
                    snapshot.word_ids[case.start],
                    snapshot.word_ids[case.target],
                    case.constraints,
                    snapshot.incoming,
                    snapshot.outgoing,
                    settings.expansions,
                )
                return (
                    RegularSearchResult(
                        start_path=tuple(snapshot.words[v] for v in result.path)
                    )
                    if result.path
                    else None
                )

            operation: ProductionOperation = compact_operation
        case "collide-snapshot":
            if any(case.mode != "collide" for case in cases):
                raise ValueError(
                    "The model-free Collide check requires Collide queries."
                )
            policy = ServingManifest.model_validate_json(
                settings.manifest.read_text()
            ).search.collide
            if policy.heuristic_weight != 0:
                raise ValueError(
                    "This check requires the selected zero-heuristic Collide policy."
                )

            # Prepare the selected Collide engine without loading an unused regular model.
            collide = CollideShortestPathSearch(
                UniformCostScorer(),
                max_cost=float("inf"),
                alternate_lanes=policy.alternate_lanes,
                link_lookup=snapshot,
            )

            async def collide_operation(
                case: ProductionCase,
            ) -> CollideSearchResult | None:
                """Use the public Collide algorithm with saved outgoing links."""
                return await collide.search_collide(
                    case.start,
                    case.target,
                    case.constraints,
                    settings.expansions,
                    timeout_seconds=settings.seconds,
                )

            operation = collide_operation
        case "learned-database" | "learned-snapshot":
            predictor = LearnedCostPredictor.load(
                settings.manifest, torch.device("cpu")
            )
            algorithm = build_learned_search(
                predictor,
                ServingManifest.model_validate_json(
                    settings.manifest.read_text()
                ).search,
            )
            if settings.method == "learned-snapshot":
                algorithm.regular.link_lookup = snapshot
                algorithm.collide.link_lookup = snapshot

            async def learned_operation(
                case: ProductionCase,
            ) -> RegularSearchResult | CollideSearchResult | None:
                """Call the public algorithm with its own mode and the fixed resource limits."""
                search = (
                    algorithm.regular.search_regular
                    if case.mode == "regular"
                    else algorithm.collide.search_collide
                )
                return await search(
                    case.start,
                    case.target,
                    case.constraints,
                    settings.expansions,
                    timeout_seconds=settings.seconds,
                )

            operation = learned_operation

    report = ProductionReport(
        load_seconds=time.perf_counter() - started,
        method=settings.method,
        concurrency=settings.concurrency,
        expansions=settings.expansions,
        timeout_seconds=None if settings.method == "compact" else settings.seconds,
    )

    # The tagged snapshot supplies a cheap independent check of selected live link sets.
    for case in cases:
        async with ASYNC_SESSION_MAKER() as session:
            live = await get_links({case.start, case.target}, session, case.constraints)
        for word in (case.start, case.target):
            expected = {
                edge.target for edge in snapshot.successors(word, case.constraints)
            }
            actual = {edge.target for edge in live.get(word, ())}
            report.snapshot_mismatches += int(expected != actual)

    # Run a bounded batch. Queue time is separate from execution and all failures remain present.
    submitted = time.perf_counter()
    admission = asyncio.Semaphore(settings.concurrency)
    report.queries = list(
        await asyncio.gather(
            *(measure_query(case, operation, admission, submitted) for case in cases)
        )
    )
    report.batch_seconds = time.perf_counter() - submitted

    # Validate outside the timed batch against live links, including both Collide lanes.
    validated = []
    for row in report.queries:
        result = row.result
        legal = True
        if result is not None:
            paths = [result.start_path]
            if isinstance(result, CollideSearchResult):
                paths.append(result.target_path)
            sources = {word for path in paths for word in path[:-1]}
            async with ASYNC_SESSION_MAKER() as session:
                edges = await get_links(sources, session, row.constraints)
            legal = all(
                right in {edge.target for edge in edges.get(left, ())}
                for path in paths
                for left, right in pairwise(path)
            )
        validated.append(row.model_copy(update={"legal": legal}))
    report.queries = validated

    # VmHWM describes this program, independent of any parent process's earlier peak.
    status = dict(
        line.split(":", 1)
        for line in Path("/proc/self/status").read_text().splitlines()
    )
    report.peak_rss_mib = int(status["VmHWM"].split()[0]) / 1024
    # The container peak also includes charged file pages and interpreter startup.
    cgroup_peak = Path("/sys/fs/cgroup/memory.peak")
    if cgroup_peak.exists():
        report.cgroup_peak_mib = int(cgroup_peak.read_text()) / 1024**2
    report.validation_pass = report.snapshot_mismatches == 0 and all(
        row.legal and row.error is None for row in report.queries
    )
    settings.output.parent.mkdir(parents=True, exist_ok=True)
    settings.output.write_text(report.model_dump_json(indent=2))
    await ASYNC_ENGINE.dispose()
    print(report.model_dump_json(exclude={"queries"}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    asyncio.run(measure(CliApp.run(ProductionSettings)))
