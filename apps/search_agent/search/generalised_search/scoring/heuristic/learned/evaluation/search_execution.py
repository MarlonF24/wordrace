"""Run one route search and measure how much work it takes.

Use a graph already filtered for this case. Count how many words the
search reads and scores. Record when it first finds a route as well as
how long it takes to return its final answer. search_evaluation compares
these measurements across models and sets of game rules.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from itertools import pairwise
from typing import NamedTuple

import igraph as ig
import numpy as np
import torch
from search_agent.db import GameMode
from search_agent.search.benchmark import BenchmarkReference
from search_agent.search.contracts import (
    CollideSearchPolicy,
    CollideSearchResult,
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
    LookupWord,
    MeetingResult,
    RegularSearchResult,
    SearchPolicy,
)
from search_agent.search.generalised_search.algorithm import (
    GeneralisedShortestPathSearch,
)
from search_agent.search.generalised_search.contracts import SearchLink
from search_agent.search.generalised_search.frontier import BoundLinkLookup, LinkBatch
from search_agent.search.generalised_search.scoring.informed import make_policy_scorer

from ...heuristic import (
    BoundHeuristic,
    CallableHeuristic,
    Heuristic,
)
from ..features.assembly import (
    PairFeatureAssembler,
)
from ..features.graph.lookup import (
    GraphFeatures,
)
from ..features.rules import (
    encode_rule_flags,
)
from ..models.common import (
    CostModel,
)
from ..models.outputs import (
    INFERENCE_BATCH_SIZE,
)
from .report_tables import route_measurements

# Reuse the immutable default when callers leave search ordering unspecified.
DEFAULT_SEARCH_POLICY = SearchPolicy()
"""Default immutable ordering policy used when evaluation supplies no override."""


class VertexHeuristic:
    """Score exported vertex IDs with identical numerical encoding to word serving."""

    def __init__(
        self,
        model: CostModel,
        graph_features: GraphFeatures,
        embeddings: np.ndarray,
        rules: LinkLookupConstraints,
        unreachable_penalty: float = 0,
        unavailable_language: bool = False,
    ) -> None:
        """Bind prepared model/tables without reopening artifacts for each query."""
        self.graph_features, self.model = graph_features, model
        """graph_features: Prepared graph measurements shared across queries.

        model: Numerical model that predicts costs from assembled rows."""
        self.feature_seconds = 0.0
        """Accumulated seconds spent gathering and assembling inputs."""
        self.inference_seconds = 0.0
        """Accumulated seconds spent executing model predictions."""
        self.unreachable_penalty = unreachable_penalty
        """Cost units added in proportion to predicted unreachability."""
        self.unavailable_language = unavailable_language
        """Whether words with absent required language vectors receive infinite scores."""
        self.gatherers: dict[int, Callable[[np.ndarray], np.ndarray]] = {}
        """Prepared graph-feature gatherers indexed by target vertex ID."""
        language = model.features.language
        self.embeddings, self.rules, self.language = (
            embeddings,
            rules,
            language,
        )
        """embeddings: Language vectors indexed by exported vertex ID.

        rules: Word form, field/POS masks, and traversal direction encoded in model inputs.

        language: Whether the model requires language vectors."""
        self.encoder = PairFeatureAssembler(language)
        """Assembler that combines endpoint inputs and rule flags into model rows."""
        self.flags = torch.from_numpy(encode_rule_flags(rules)).unsqueeze(0)
        """Encoded rule row reused across the query's source batches."""

    def __call__(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Limit each numerical prediction batch to the same size used in serving."""
        values = np.empty(len(sources), dtype=np.float32)
        for start in range(0, len(sources), INFERENCE_BATCH_SIZE):
            section = slice(start, start + INFERENCE_BATCH_SIZE)
            values[section] = self._batch(sources[section], target)
        return values

    @torch.inference_mode()
    def _batch(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Estimate remaining costs without pruning a legal move on model confidence."""
        if not len(sources):
            return np.empty(0, dtype=np.float32)
        preparation_started = time.perf_counter()
        source = torch.empty((len(sources), 0))
        target_tensor = source
        if self.language:
            source = torch.from_numpy(
                np.nan_to_num(self.embeddings[sources], nan=0, posinf=0, neginf=0)
            )
            target_tensor = torch.from_numpy(
                np.nan_to_num(self.embeddings[target], nan=0, posinf=0, neginf=0)
            ).expand_as(source)
        # Both populated and empty providers return the model's declared graph columns.
        gather = self.gatherers.get(target)
        if gather is None:
            gather = self.graph_features.bind_target(target, self.rules)
            self.gatherers[target] = gather
        graph = torch.from_numpy(gather(sources))
        encoded = self.encoder(
            source, target_tensor, self.flags.expand(len(sources), -1), graph
        )
        self.feature_seconds += time.perf_counter() - preparation_started
        prediction_started = time.perf_counter()
        result = self.model(encoded)
        self.inference_seconds += time.perf_counter() - prediction_started
        values = result.cost.numpy().clip(0) + self.unreachable_penalty * (
            1 - result.reachable_logit.sigmoid().numpy()
        )
        if self.language and self.unavailable_language:
            missing = ~np.isfinite(self.embeddings[sources]).all(axis=1) | (
                not np.isfinite(self.embeddings[target]).all()
            )
            values[missing] = np.inf
        values[sources == target] = 0
        return values


class ArrayHeuristic(Heuristic):
    """Adapt numerical vertex scoring to the production engine's word-node interface."""

    def __init__(
        self,
        predict: Callable[[np.ndarray, int], np.ndarray],
        word_ids: dict[str, int],
        *,
        is_admissible: bool = False,
        is_consistent: bool = False,
    ) -> None:
        """Store CPU predictions and the exported word mapping without database access."""
        self.is_admissible = is_admissible
        """Caller assertion of BoundHeuristic.is_admissible for the adapted estimates."""
        self.is_consistent = is_consistent
        """Caller assertion of BoundHeuristic.is_consistent for the adapted estimates."""
        self.predict, self.word_ids = predict, word_ids
        """predict: Numerical predictor accepting source vertex IDs and one target vertex ID.

        word_ids: Exported vertex ID for each normalized dictionary key."""

    async def bind_target(
        self, target: LookupWord, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Prepare one target word; numerical predictions already retain these rules."""
        del constraints
        target_id = self.word_ids[target]

        async def score_words(words: Collection[LookupWord]) -> dict[LookupWord, float]:
            """Associate numerical predictions with normalized words in the supplied batch."""
            ordered = tuple(words)
            values = self.predict(
                np.array([self.word_ids[word] for word in ordered], dtype=np.int64),
                target_id,
            )
            return dict(zip(ordered, map(float, values), strict=True))

        return CallableHeuristic(
            score_words,
            is_admissible=self.is_admissible,
            is_consistent=self.is_consistent,
        )


class BoundInMemoryLinkLookup(NamedTuple):
    """Read an already projected igraph graph under its original traversal constraints."""

    graph: ig.Graph
    """Rule-filtered graph whose neighbor indices this reader returns."""
    words: list[str]
    """Dictionary keys indexed by graph vertex ID."""
    word_ids: dict[str, int]
    """Graph vertex ID for each dictionary key."""
    constraints: LinkLookupConstraints
    """Word form, field/POS masks, and traversal direction used by this reader."""
    observe: Callable[[int], None]
    """Callback that counts words whose neighbors are requested."""

    async def __call__(self, words: Collection[LookupWord]) -> LinkBatch:
        """Record expanded words and read their unique projected outgoing neighbours."""
        self.observe(len(words))
        return {
            word: tuple(
                SearchLink(self.words[node])
                for node in self.graph.neighbors(self.word_ids[word], mode="out")
            )
            for word in words
        }


class InMemoryLinkLookup:
    """Bind an immutable projected graph to the rules used to construct it."""

    def __init__(
        self,
        graph: ig.Graph,
        words: list[str],
        word_ids: dict[str, int],
        constraints: LinkLookupConstraints,
        observe: Callable[[int], None],
    ) -> None:
        """Retain shared graph data and a request-local expansion observer."""
        self.graph, self.words, self.word_ids = graph, words, word_ids
        """graph: Rule-filtered graph used by in-memory search evaluation.

        words: Dictionary keys indexed by graph vertex ID.

        word_ids: Graph vertex ID for each dictionary key."""
        self.constraints, self.observe = constraints, observe
        """constraints: Complete rules and direction used by this reader.

        observe: Callback used to count requested source words."""

    def bind_constraints(self, rules: EdgeConstraints) -> BoundLinkLookup:
        """Return a reader only when its graph projection matches the requested masks."""
        bound = LinkLookupConstraints.from_rules(rules, self.constraints.edge_direction)
        if bound != self.constraints:
            raise ValueError(
                "Memory graph projection differs from the requested rules."
            )
        return BoundInMemoryLinkLookup(
            self.graph, self.words, self.word_ids, bound, self.observe
        )


async def search_case(
    graph: ig.Graph,
    words: list[str],
    word_ids: dict[str, int],
    source: int,
    target: int,
    heuristic: Callable[[np.ndarray, int], np.ndarray],
    budget: int,
    mode: GameMode,
    seconds: float,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
    observer: Callable[[np.ndarray], None] | None = None,
    *,
    lookup_constraints: LinkLookupConstraints | None = None,
    is_admissible: bool = False,
    is_consistent: bool = False,
    reference: BenchmarkReference | None = None,
) -> dict[str, object]:
    """Time one regular or Collide search and check the returned moves.

    Args:
        graph: Graph already filtered to the allowed links and direction.
        words: Dictionary spelling for each vertex ID.
        word_ids: Inverse mapping from spellings to those IDs.
        source: Vertex ID where the first side starts.
        target: Fixed destination or the other starting ID in Collide.
        heuristic: Estimate costs for a batch of IDs and a destination ID.
        budget: How many words both sides together may read links for.
        mode: Use regular for a fixed destination or collide for a shared word.
        seconds: Time allowed for the search after preparing both sides.
        policy: How to use estimates when deciding which paths to try.
        observer: If supplied, receive candidate IDs before scoring. Training
            uses this to collect words encountered by search.
        lookup_constraints: Rules used to prepare the graph. By default assume
            outgoing links to lemmas with all sections and parts of speech enabled.
        is_admissible: Whether estimates never exceed the cheapest remaining cost.
        is_consistent: Whether an estimate can drop by at most the cost of a move.
            Leave both guarantees off unless they hold for every word.
        reference: Known result for the same query. Omit to skip cost comparison.

    Returns:
        Measurements for one report row, including errors or missing routes.
        A successful comparable route also reports how many extra moves it took.
    """
    from search_agent.search.benchmark import (
        BenchmarkCase,
        BenchmarkTelemetry,
        measure_query,
        result_paths,
    )

    # Keep one expansion allowance and one first-solution clock across both frontiers.
    constraints = lookup_constraints or LinkLookupConstraints.from_rules(
        EdgeConstraints(), EdgeDirection.OUTGOING
    )
    started = time.perf_counter()
    expanded = 0
    scored_words = 0
    first_solution_seconds: float | None = None

    def record_expansion(count: int) -> None:
        """Count words actually read after the shared engine applies its expansion budget."""
        nonlocal expanded
        expanded += count

    def record_solution() -> None:
        """Retain the first published solution's latency independently of later improvements."""
        nonlocal first_solution_seconds
        if first_solution_seconds is None:
            first_solution_seconds = time.perf_counter() - started

    def observe_and_score(sources: np.ndarray, goal: int) -> np.ndarray:
        """Expose candidate IDs before scoring them for optional teacher-data collection."""
        nonlocal scored_words
        scored_words += len(sources)
        if observer is not None:
            observer(sources)
        return heuristic(sources, goal)

    # Read links from the test graph so that timing excludes database queries.
    lookup = InMemoryLinkLookup(graph, words, word_ids, constraints, record_expansion)
    scorer = make_policy_scorer(
        ArrayHeuristic(
            observe_and_score,
            word_ids,
            is_admissible=is_admissible,
            is_consistent=is_consistent,
        ),
        policy,
    )

    # A regular run keeps the target fixed. Collide can expand both ends.
    if mode == GameMode.REGULAR:
        search = GeneralisedShortestPathSearch.one_way(
            scorer,
            link_lookup=lookup,
            max_cost=float("inf"),
            solution_callback=record_solution,
        )
    elif mode == GameMode.COLLIDE:
        search = GeneralisedShortestPathSearch.collide(
            scorer,
            link_lookup=lookup,
            max_cost=float("inf"),
            solution_callback=record_solution,
            alternate_lanes=policy.alternate_lanes
            if isinstance(policy, CollideSearchPolicy)
            else False,
        )
    else:
        raise ValueError(f"Unknown search mode: {mode}.")

    async def operation(case: BenchmarkCase) -> MeetingResult | None:
        """Return both paths so the benchmark can interpret them for this game mode."""
        return await search.search(
            case.start, case.target, constraints, budget, timeout_seconds=seconds
        )

    async def validate(
        case: BenchmarkCase, result: RegularSearchResult | CollideSearchResult
    ) -> bool:
        """Check every returned click after the timed operation.

        Args:
            case: The query whose rules have already been applied to the graph.
            result: Returned route in click order for each side.

        Returns:
            Whether the graph contains a link for every consecutive word pair.
        """
        del case
        return all(
            graph.are_adjacent(word_ids[left], word_ids[right])
            for path in result_paths(result)
            for left, right in pairwise(path)
        )

    def telemetry() -> BenchmarkTelemetry:
        """Expose measurements owned by this request's providers and model."""
        return BenchmarkTelemetry(
            first_solution_seconds=first_solution_seconds,
            expansions=expanded,
            scored_words=scored_words,
            feature_seconds=getattr(heuristic, "feature_seconds", None),
            inference_seconds=getattr(heuristic, "inference_seconds", None),
        )

    # Common measurement preserves errors and validates endpoints consistently across backends.
    case = BenchmarkCase(
        identifier=f"{source}-{target}-{mode.value}",
        start=words[source],
        target=words[target],
        mode=mode,
        constraints=constraints,
        reference=reference or BenchmarkReference(),
    )
    measurement = await measure_query(
        case,
        operation,
        algorithm="offline",
        telemetry=telemetry,
        validate_path=validate,
        max_expansions=budget,
        timeout_seconds=seconds,
    )
    return route_measurements(measurement)
