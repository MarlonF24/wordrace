"""Measure configured searches on frozen queries without changing their search limits.

A case fixes its endpoints, game objective and legal-link rules. Search callables
own their expansion allowances and cooperative timeouts. This module records each
outcome, validates returned paths, and compares costs only when the reference uses
the same graph. A missing result never establishes that its endpoints are unreachable.

The generic measurement functions have no model or database dependency. The CLI
assembly at the bottom imports only the selected backends. Configured runs use the
saved array graph for exact references; live database searches retain their wider
vocabulary and are reported as incomparable with those snapshot references.
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Self

import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

from search_agent.search.contracts import (
    CollideSearchResult,
    EdgeConstraints,
    Finite,
    LookupWord,
    MeetingResult,
    RegularSearchResult,
    SearchAlgorithms,
)

logger = logging.getLogger(__name__)
"""Logger for messages emitted by this module."""

# Keep scalar constraints consistent across case metadata and collected measurements.
type NonemptyString = Annotated[str, StringConstraints(strict=True, min_length=1)]
"""A string containing at least one character; whitespace is preserved."""
type SearchMode = Literal["regular", "collide"]
"""Whether the query seeks a directed route or a common outgoing meeting."""
type SearchResult = RegularSearchResult | CollideSearchResult
"""Public regular or Collide path result returned by a benchmark operation."""
type BenchmarkStatus = Literal["success", "no_route", "invalid", "error"]
"""Outcome of an operation after checking its returned path structure and legality."""
type ReferenceStatus = Literal["reachable", "unreachable", "unavailable"]
"""Whether an exact reference proves reachability, proves unreachability, or supplies no answer."""
type ReferenceComparison = ReferenceStatus | Literal["incomparable"]
"""Reference status, including incomparable when the candidate uses a different graph or move rules."""


class BenchmarkPreset(StrEnum):
    """Select a built-in benchmark preset without loading unselected backends."""

    ARRAY = "array"
    """Search the saved tagged graph arrays with the production uniform-cost configuration."""
    DATABASE = "database"
    """Read legal neighbors directly from the live dictionary database."""
    IGRAPH = "igraph"
    """Run exact graph search over the configured snapshot."""
    LEARNED = "learned"
    """Order graph search with the explicitly configured trained model."""


class BenchmarkReference(BaseModel):
    """Record an exact answer independently of any bounded candidate search.

    Reachable references require a finite nonnegative cost. Unreachable references
    establish that no path exists in their graph; unavailable references establish
    no answer. snapshot_id identifies the graph when the caller can supply one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: ReferenceStatus = "unavailable"
    """What the exact reference establishes about this query."""
    cost: Finite[NonNegativeFloat] | None = None
    """Exact cheapest solution cost for a reachable query; otherwise None."""
    snapshot_id: NonemptyString | None = None
    """Identity of the graph used for the reference, or None when unspecified."""

    @model_validator(mode="after")
    def require_cost_for_reachable_reference(self) -> Self:
        """Require a cost exactly when the reference establishes a reachable route."""
        if (self.status == "reachable") != (self.cost is not None):
            raise ValueError("Only a reachable reference must contain a cost.")
        return self


class BenchmarkCase(BaseModel):
    """Describe one immutable query shared by every compared implementation.

    identifier distinguishes this query from other cases, including repetitions of
    the same endpoints. Endpoints follow LookupWord normalization. The mode selects
    a directed route or two outgoing routes to a common word. constraints always
    contains complete game rules, rather than a name from a predefined catalogue.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    identifier: NonemptyString
    """Unique name for this case, including repeated queries with the same endpoints."""
    start: LookupWord
    """Normalized initial word of the first search path."""
    target: LookupWord
    """Normalized destination for regular search, or initial word of the second Collide path."""
    mode: SearchMode
    """Objective to solve: a directed route or two outgoing paths to a shared word."""
    constraints: EdgeConstraints
    """Complete word-form, dictionary-field, and POS rules for this query."""
    reference: BenchmarkReference = Field(default_factory=BenchmarkReference)
    """Independent exact answer used to assess route quality."""


class BenchmarkTelemetry(BaseModel):
    """Hold optional observations collected within one query's own operation.

    Durations use seconds. expansions counts words whose neighbours were read,
    summed across active frontiers. scored_words counts words passed to heuristics.
    Missing observations remain None; zero describes an observed absence of work.
    A telemetry callback must use request-local counters so concurrent calls cannot
    include each other's work.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    first_solution_seconds: Finite[NonNegativeFloat] | None = None
    """Seconds from operation start until its first solution; None when unobserved."""
    expansions: NonNegativeInt | None = None
    """Words whose neighbors were read across both frontiers; None when unobserved."""
    scored_words: NonNegativeInt | None = None
    """Words submitted to heuristic scoring; None when unobserved."""
    feature_seconds: Finite[NonNegativeFloat] | None = None
    """Seconds spent constructing model inputs; None when unobserved."""
    inference_seconds: Finite[NonNegativeFloat] | None = None
    """Seconds spent predicting with the model; None when unobserved."""


class BenchmarkQueryMeasurement(BenchmarkTelemetry):
    """Keep a query outcome, including unsuccessful calls and validation failures.

    elapsed_seconds measures the operation, excluding subsequent path validation.
    cost uses MeetingResult.cost when supplied; API path results use their number
    of moves, matching the dictionary's unit-cost edges. legal is None when no
    independent edge validator was supplied or no route was returned. extra_cost
    is defined only for successful routes with a comparable reachable reference.
    Resource-limit fields describe the configured callable when those limits are
    known; None represents an unspecified limit or an unbounded exact backend.
    """

    case: BenchmarkCase
    """Frozen query and exact-reference metadata used for this measurement."""
    algorithm: NonemptyString
    """Name of the configured operation that handled this query."""
    status: BenchmarkStatus
    """Accepted route, absent route, invalid returned route, or operation error."""
    elapsed_seconds: Finite[NonNegativeFloat]
    """Seconds spent executing the operation, before independent path validation."""
    result: SearchResult | None = None
    """Returned paths, or None when no result was obtained."""
    cost: Finite[NonNegativeFloat] | None = None
    """Combined move cost of a returned result, or None when unavailable."""
    legal: bool | None = None
    """Result of independent edge validation; None if no path or validator was available."""
    error: str | None = None
    """Description of an operation or validation failure, or None."""
    reference_status: ReferenceComparison
    """Whether the exact answer is available and comparable with this operation."""
    extra_cost: float | None = Field(default=None, allow_inf_nan=False)
    """Returned cost minus the comparable exact cost; None when that comparison is unavailable."""
    max_expansions: NonNegativeInt | None = None
    """Configured shared word-expansion allowance, or None when unspecified or unbounded."""
    timeout_seconds: NonNegativeFloat | None = None
    """Configured operation timeout in seconds, or None when unspecified or unbounded."""

    @property
    def success(self) -> bool:
        """Return whether the operation produced an accepted complete route."""
        return self.status == "success"

    @property
    def length(self) -> int | None:
        """Return the number of moves in the returned paths, including both Collide lanes."""
        if self.result is None:
            return None
        return sum(len(path) - 1 for path in result_paths(self.result))


# A neutral MeetingResult preserves custom move costs; API results imply unit costs.
type BenchmarkOperation = Callable[
    [BenchmarkCase], Awaitable[SearchResult | MeetingResult | None]
]
"""Asynchronous operation that solves one frozen case; None means no route was found."""
type PathValidator = Callable[[BenchmarkCase, SearchResult], Awaitable[bool]]
"""Asynchronously check whether a returned path follows the case rules."""
type TelemetryReader = Callable[[], BenchmarkTelemetry]
"""Read observations belonging to the operation currently being measured."""


class BenchmarkAlgorithm(NamedTuple):
    """Associate a stable name with an already configured asynchronous operation.

    Set reference_comparable only when the operation uses the reference graph's
    vocabulary and legal moves. validate_path can check returned edges independently
    after timing. Limits are reporting metadata; the operation must enforce them.
    """

    name: str
    """Stable label used in measurements and summary groups."""
    search: BenchmarkOperation
    """Already configured asynchronous operation that enforces its own execution limits."""
    reference_comparable: bool = True
    """Whether this operation uses the reference graph vocabulary and legal moves."""
    validate_path: PathValidator | None = None
    """Optional independent edge validator, called after operation timing."""
    max_expansions: int | None = None
    """Expansion allowance reported as metadata; the operation must enforce it."""
    timeout_seconds: float | None = None
    """Timeout in seconds reported as metadata; the operation must enforce it."""


def result_paths(result: SearchResult) -> tuple[tuple[str, ...], ...]:
    """Return forward traversal paths, including the second path for Collide results."""
    if isinstance(result, CollideSearchResult):
        return result.start_path, result.target_path
    return (result.start_path,)


def _check_result_structure(case: BenchmarkCase, result: SearchResult) -> None:
    """Reject incorrect result modes, endpoints and common-word meetings."""
    # Each objective requires a complete path beginning at its requested roots.
    collide = isinstance(result, CollideSearchResult)
    if (case.mode == "collide") != collide:
        raise ValueError("The result type differs from the case's search objective.")
    if not result.start_path or result.start_path[0] != case.start:
        raise ValueError(
            "The returned start path does not begin at the requested word."
        )

    # Regular paths end at the goal; both Collide paths end at one meeting word.
    if isinstance(result, CollideSearchResult):
        if not result.target_path or result.target_path[0] != case.target:
            raise ValueError(
                "The returned target path does not begin at the requested word."
            )
        if result.start_path[-1] != result.target_path[-1]:
            raise ValueError("The returned Collide paths do not reach the same word.")
    elif result.start_path[-1] != case.target:
        raise ValueError(
            "The returned regular path does not reach the requested target."
        )


async def measure_query(
    case: BenchmarkCase,
    operation: BenchmarkOperation,
    *,
    algorithm: str,
    telemetry: TelemetryReader | None = None,
    validate_path: PathValidator | None = None,
    reference_comparable: bool = True,
    max_expansions: int | None = None,
    timeout_seconds: float | None = None,
) -> BenchmarkQueryMeasurement:
    """Time one operation and retain ordinary failures as typed measurement rows.

    The caller owns warm-up, concurrency admission and any cooperative search
    timeout. This function adds no outer timeout. Caller cancellation propagates.
    The optional telemetry reader is called once after execution, including when
    execution fails. Path validation runs after the measured operation finishes.
    """
    # Time the search alone, retaining exceptions without classifying them as unreachable.
    started = time.perf_counter()
    result: SearchResult | None = None
    cost: float | None = None
    error: str | None = None
    status: BenchmarkStatus = "no_route"
    try:
        answer = await operation(case)
        if isinstance(answer, MeetingResult):
            cost = answer.cost
            result = (
                answer.regular_result()
                if case.mode == "regular"
                else answer.collide_result()
            )
        else:
            result = answer
            if result is not None:
                cost = float(sum(len(path) - 1 for path in result_paths(result)))
        status = "success" if result is not None else "no_route"
    except Exception as exception:
        logger.exception("Search %s failed for case %s", algorithm, case.identifier)
        status, error = "error", f"{type(exception).__name__}: {exception}"
    elapsed_seconds = time.perf_counter() - started

    # Read request-local counters independently of the result's success.
    observations = BenchmarkTelemetry()
    if telemetry is not None:
        try:
            observations = telemetry()
        except Exception as exception:
            logger.exception("Measurement failed for %s/%s", algorithm, case.identifier)
            status, error = (
                "error",
                f"Telemetry {type(exception).__name__}: {exception}",
            )

    # Validate complete routes outside timing, preserving malformed results for diagnosis.
    legal: bool | None = None
    if result is not None and status == "success":
        try:
            _check_result_structure(case, result)
            if cost is None or not math.isfinite(cost) or cost < 0:
                cost = None
                raise ValueError("The returned route has an invalid cost.")
            if validate_path is not None:
                legal = await validate_path(case, result)
                if not legal:
                    raise ValueError("The returned route contains an illegal move.")
        except ValueError as exception:
            status, error, legal = "invalid", str(exception), False
        except Exception as exception:
            logger.exception("Measurement failed for %s/%s", algorithm, case.identifier)
            status, error = (
                "error",
                f"Validation {type(exception).__name__}: {exception}",
            )

    # Compare only equivalent graphs; a bounded failure is separate from the reference answer.
    reference = case.reference
    comparison: ReferenceComparison = reference.status
    if not reference_comparable and reference.status != "unavailable":
        comparison = "incomparable"
    extra_cost: float | None = None
    if status == "success" and cost is not None:
        if comparison == "unreachable":
            status, legal, error = (
                "invalid",
                False,
                "The returned route contradicts an exact unreachable reference.",
            )
        elif comparison == "reachable" and reference.cost is not None:
            if cost < reference.cost:
                status, legal, error = (
                    "invalid",
                    False,
                    "The returned cost is below the exact reference cost.",
                )
            else:
                extra_cost = cost - reference.cost

    return BenchmarkQueryMeasurement(
        case=case,
        algorithm=algorithm,
        status=status,
        elapsed_seconds=elapsed_seconds,
        result=result,
        cost=cost,
        legal=legal,
        error=error,
        reference_status=comparison,
        extra_cost=extra_cost,
        max_expansions=max_expansions,
        timeout_seconds=timeout_seconds,
        **observations.model_dump(),
    )


async def run_benchmark(
    cases: Sequence[BenchmarkCase], algorithms: Sequence[BenchmarkAlgorithm]
) -> tuple[BenchmarkQueryMeasurement, ...]:
    """Run each named operation against each frozen case, preserving input order.

    Identifiers and algorithm names must be nonempty and unique within the run.
    Operations execute sequentially; concurrency experiments can use measure_query
    directly while retaining their own admission and response-time measurements.
    """
    # Reject ambiguous identities before executing any expensive provider work.
    if not cases or len({case.identifier for case in cases}) != len(cases):
        raise ValueError(
            "Benchmark cases require a nonempty collection of unique identifiers."
        )
    if (
        not algorithms
        or any(not item.name for item in algorithms)
        or len({item.name for item in algorithms}) != len(algorithms)
    ):
        raise ValueError("Benchmark algorithms require nonempty, unique names.")

    # Compare the same queries and retain unsuccessful operations in the returned population.
    rows: list[BenchmarkQueryMeasurement] = []
    for case in cases:
        for candidate in algorithms:
            rows.append(
                await measure_query(
                    case,
                    candidate.search,
                    algorithm=candidate.name,
                    validate_path=candidate.validate_path,
                    reference_comparable=candidate.reference_comparable,
                    max_expansions=candidate.max_expansions,
                    timeout_seconds=candidate.timeout_seconds,
                )
            )
    return tuple(rows)


class BenchmarkSummary(BaseModel):
    """Summarize one algorithm/objective across all queries or one exact rule set.

    Pooled percentiles use every query in the group, including failures. Rule rows
    use only that rule set; they are not averaged into a misleading pooled percentile.
    Undefined metrics remain None and are written as empty CSV cells.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    aggregation: Literal["pooled", "per_rule"]
    """Whether this row pools every rule set or describes one exact rule set."""
    algorithm: str
    """Name of the operation whose measurements are summarized."""
    mode: SearchMode
    """Regular or Collide objective shared by the summarized measurements."""
    rules: str | None
    """Serialized rule set for a per-rule row; None for a pooled row."""
    queries: int
    """Number of measured queries, including unsuccessful operations."""
    successes: int
    """Queries that returned an accepted complete route."""
    no_routes: int
    """Queries for which the bounded operation returned no route."""
    invalid: int
    """Queries whose returned route failed structure or legality checks."""
    errors: int
    """Queries whose operation or validation raised an error."""
    reference_reachable: int
    """Queries with a comparable exact reference proving a route exists."""
    reference_unreachable: int
    """Queries with a comparable exact reference proving no route exists."""
    reference_unavailable: int
    """Queries without an exact reference answer."""
    reference_incomparable: int
    """Queries whose candidate graph or moves differ from the reference."""
    reachable_success_rate: float | None
    """Fraction of reference-reachable queries that returned an accepted route; None for an empty denominator."""
    mean_seconds: float
    """Mean operation duration in seconds across all queries, including failures."""
    p50_seconds: float
    """Median operation duration in seconds across all queries, including failures."""
    p95_seconds: float
    """95th percentile of operation duration in seconds across all queries, including failures."""
    mean_cost: float | None
    """Mean combined move cost of successful results; None when none succeeded."""
    mean_extra_cost: float | None
    """Mean excess over the exact cost where a successful comparable reference exists."""
    mean_expansions: float | None
    """Mean observed number of neighbor reads; missing observations are excluded."""


def _rule_description(rules: EdgeConstraints) -> str:
    """Serialize complete masks deterministically for rule grouping and exported rows."""
    import json

    return json.dumps(
        {
            "lemmatized": rules.lemmatized,
            "available_lexical_fields": sorted(
                field.value for field in rules.available_lexical_fields
            ),
            "available_pos": sorted(pos.value for pos in rules.available_pos),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _mean_present(values: Sequence[float | int | None]) -> float | None:
    """Average observed values while retaining an undefined result for an empty population."""
    present = [value for value in values if value is not None]
    return statistics.fmean(present) if present else None


def summarize_results(
    rows: Sequence[BenchmarkQueryMeasurement],
) -> tuple[BenchmarkSummary, ...]:
    """Report pooled and per-rule statistics with explicit reference-comparison counts."""
    # Keep pooled samples and rule-specific samples separate throughout aggregation.
    groups: defaultdict[
        tuple[str, SearchMode, str | None], list[BenchmarkQueryMeasurement]
    ] = defaultdict(list)
    for row in rows:
        groups[row.algorithm, row.case.mode, None].append(row)
        groups[
            row.algorithm, row.case.mode, _rule_description(row.case.constraints)
        ].append(row)

    # Include failed operations in latency and success denominators without fabricating quality metrics.
    summaries: list[BenchmarkSummary] = []
    for (algorithm, mode, rules), population in groups.items():
        reachable = [row for row in population if row.reference_status == "reachable"]
        seconds = [row.elapsed_seconds for row in population]
        p95 = (
            statistics.quantiles(seconds, n=100, method="inclusive")[94]
            if len(seconds) > 1
            else seconds[0]
        )
        successful = [row for row in population if row.success]
        summaries.append(
            BenchmarkSummary(
                aggregation="pooled" if rules is None else "per_rule",
                algorithm=algorithm,
                mode=mode,
                rules=rules,
                queries=len(population),
                successes=len(successful),
                no_routes=sum(row.status == "no_route" for row in population),
                invalid=sum(row.status == "invalid" for row in population),
                errors=sum(row.status == "error" for row in population),
                reference_reachable=len(reachable),
                reference_unreachable=sum(
                    row.reference_status == "unreachable" for row in population
                ),
                reference_unavailable=sum(
                    row.reference_status == "unavailable" for row in population
                ),
                reference_incomparable=sum(
                    row.reference_status == "incomparable" for row in population
                ),
                reachable_success_rate=sum(row.success for row in reachable)
                / len(reachable)
                if reachable
                else None,
                mean_seconds=statistics.fmean(seconds),
                p50_seconds=statistics.median(seconds),
                p95_seconds=p95,
                mean_cost=_mean_present([row.cost for row in successful]),
                mean_extra_cost=_mean_present([row.extra_cost for row in successful]),
                mean_expansions=_mean_present([row.expansions for row in population]),
            )
        )
    return tuple(summaries)


def load_cases(path: Path) -> tuple[BenchmarkCase, ...]:
    """Read a JSON array of validated cases, rejecting duplicate query identifiers."""
    cases = TypeAdapter(tuple[BenchmarkCase, ...]).validate_json(path.read_text())
    if not cases or len({case.identifier for case in cases}) != len(cases):
        raise ValueError(
            "Case files require a nonempty collection of unique identifiers."
        )
    return cases


def write_benchmark_outputs(
    rows: Sequence[BenchmarkQueryMeasurement], output: Path
) -> None:
    """Write query-level Parquet and pooled/per-rule summary CSV files in output."""
    if not rows:
        raise ValueError("Cannot write an empty benchmark run.")

    # Flatten nested request models while retaining paths as typed Parquet string arrays.
    records: list[dict[str, object]] = []
    for row in rows:
        record = row.model_dump(exclude={"case", "result"})
        record.update(
            {
                "case_id": row.case.identifier,
                "start": row.case.start,
                "target": row.case.target,
                "mode": row.case.mode,
                "rules": _rule_description(row.case.constraints),
                "reference_cost": row.case.reference.cost,
                "reference_snapshot_id": row.case.reference.snapshot_id,
                "success": row.success,
                "length": row.length,
                "start_path": list(row.result.start_path)
                if row.result is not None
                else None,
                "target_path": list(row.result.target_path)
                if isinstance(row.result, CollideSearchResult)
                else None,
            }
        )
        records.append(record)

    # Preserve undefined values as nulls rather than substituting zero measurements.
    output.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        records,
        schema_overrides={
            "start_path": pl.List(pl.String),
            "target_path": pl.List(pl.String),
        },
    ).write_parquet(output / "queries.parquet")
    pl.DataFrame(
        [summary.model_dump() for summary in summarize_results(rows)]
    ).write_csv(output / "summary.csv")


class BenchmarkSettings(BaseModel):
    """Locate frozen cases and select the backends and limits for one CLI run.

    Omitted limits use production settings. Exact igraph search has no expansion
    allowance or cooperative timeout. Only selected learned runs load Torch/model
    assets. Array and igraph runs recompute exact references from the configured
    compact snapshot, outside query timing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    cases: Path
    """JSON file containing the frozen benchmark query catalogue."""
    output: Path
    """Directory in which query measurements and summary files are written."""
    algorithms: tuple[BenchmarkPreset, ...] = (BenchmarkPreset.ARRAY,)
    """Distinct backend presets to construct and compare."""
    max_expansions: NonNegativeInt | None = None
    """Override the shared expansion allowance; None uses the production setting."""
    timeout_seconds: NonNegativeFloat | None = None
    """Override the cooperative timeout in seconds; None uses the production setting."""

    @model_validator(mode="after")
    def require_selected_algorithms(self) -> Self:
        """Reject an empty or duplicate backend selection before loading any artifacts."""
        if not self.algorithms or len(set(self.algorithms)) != len(self.algorithms):
            raise ValueError("Select one or more distinct benchmark algorithms.")
        return self


async def _validate_database_path(case: BenchmarkCase, result: SearchResult) -> bool:
    """Check returned moves in the live dictionary without restricting snapshot vocabulary."""
    from search_agent.db.connections import ASYNC_SESSION_MAKER
    from search_agent.search.generalised_search.link_lookup.database_lookup import (
        DatabaseLinkLookup,
    )

    paths = result_paths(result)
    sources = {word for path in paths for word in path[:-1]}
    async with ASYNC_SESSION_MAKER() as session:
        links = await DatabaseLinkLookup(session).bind_constraints(case.constraints)(
            sources
        )
    return all(
        right in {edge.target for edge in links.get(left, ())}
        for path in paths
        for left, right in pairwise(path)
    )


def _case_operation(searches: SearchAlgorithms) -> BenchmarkOperation:
    """Select the case objective from a pair of already configured public searches."""

    async def search(case: BenchmarkCase) -> SearchResult | None:
        """Run the objective-specific callable with the case's frozen rules."""
        operation = searches.regular if case.mode == "regular" else searches.collide
        return await operation(case.start, case.target, case.constraints)

    return search


async def run_configured_benchmark(
    settings: BenchmarkSettings,
) -> tuple[BenchmarkQueryMeasurement, ...]:
    """Load selected backends, measure frozen cases and write query/summary artifacts."""
    from search_agent.environment import ENV
    from search_agent.search.assembly import (
        build_array_search,
        build_database_search,
        build_learned_search,
    )

    # Resolve omitted budgets once so output rows describe the actual configured calls.
    cases = load_cases(settings.cases)
    max_expansions = (
        ENV.search_max_expansions
        if settings.max_expansions is None
        else settings.max_expansions
    )
    timeout_seconds = (
        ENV.search_timeout_seconds
        if settings.timeout_seconds is None
        else settings.timeout_seconds
    )
    algorithms: list[BenchmarkAlgorithm] = []
    from search_agent.search.igraph_search.oracle import ArrayGraphOracle

    oracle: ArrayGraphOracle | None = None

    # Exact comparisons use one shared vocabulary and relation store, never a live-DB assumption.
    if {"array", "igraph"}.intersection(settings.algorithms):
        from search_agent.search.generalised_search.link_lookup.array_lookup import (
            ArrayGraph,
        )

        snapshot = ArrayGraph.load(
            ENV.search_graph_dir / "nodes.parquet", ENV.search_graph_dir / "tagged"
        )
        oracle = ArrayGraphOracle(snapshot, ENV.max_filtered_graph_cache_size)
        cases = tuple(
            [
                case.model_copy(update={"reference": await oracle.reference(case)})
                for case in cases
            ]
        )

    # Load and construct only the requested search implementations.
    for name in settings.algorithms:
        if name == "array":
            assert oracle is not None
            searches = build_array_search(
                oracle.snapshot,
                max_expansions=max_expansions,
                timeout_seconds=timeout_seconds,
            )
            algorithms.append(
                BenchmarkAlgorithm(
                    name,
                    _case_operation(searches),
                    True,
                    oracle.validate,
                    max_expansions,
                    timeout_seconds,
                )
            )
        elif name == "igraph":
            assert oracle is not None
            algorithms.append(
                BenchmarkAlgorithm(name, oracle.search, True, oracle.validate)
            )
        elif name == "database":
            searches = build_database_search(
                max_expansions=max_expansions, timeout_seconds=timeout_seconds
            )
            algorithms.append(
                BenchmarkAlgorithm(
                    name,
                    _case_operation(searches),
                    False,
                    _validate_database_path,
                    max_expansions,
                    timeout_seconds,
                )
            )
        else:
            import torch

            from search_agent.search.generalised_search.scoring.heuristic.learned.serving.config import (
                ServingManifest,
            )
            from search_agent.search.generalised_search.scoring.heuristic.learned.serving.predictor import (
                LearnedCostPredictor,
            )

            manifest = ServingManifest.model_validate_json(
                ENV.search_model_path.read_text()
            )
            predictor = LearnedCostPredictor.load(
                ENV.search_model_path, torch.device("cpu")
            )
            searches = build_learned_search(
                predictor,
                manifest.search,
                max_expansions=max_expansions,
                timeout_seconds=timeout_seconds,
            )
            algorithms.append(
                BenchmarkAlgorithm(
                    name,
                    _case_operation(searches),
                    False,
                    _validate_database_path,
                    max_expansions,
                    timeout_seconds,
                )
            )

    rows = await run_benchmark(cases, algorithms)
    write_benchmark_outputs(rows, settings.output)
    return rows
