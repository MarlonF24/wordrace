"""Evaluate general models on new targets, unseen masks and actual two-lane searches."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from itertools import pairwise
from typing import NamedTuple

import igraph as ig
import numpy as np
import torch
from search_agent.search.contracts import (
    CollideSearchPolicy,
    CollideSearchResult,
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
    LookupWord,
    RegularSearchResult,
    SearchPolicy,
)
from search_agent.search.generalised_search.algorithm import (
    GeneralisedShortestPathSearch,
)
from search_agent.search.generalised_search.contracts import SearchLink
from search_agent.search.generalised_search.frontier import BoundLinkLookup, LinkBatch
from search_agent.search.generalised_search.scoring.heuristic.heuristic import (
    BoundHeuristic,
    CallableHeuristic,
    Heuristic,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.assembly import (
    PairFeatureAssembler,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    GraphFeatures,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.rules import (
    encode_rule_flags,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.common import (
    CostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    INFERENCE_BATCH_SIZE,
)
from search_agent.search.generalised_search.scoring.informed import make_policy_scorer

# Reuse the immutable default when callers leave search ordering unspecified.
DEFAULT_SEARCH_POLICY = SearchPolicy()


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
        self.feature_seconds = 0.0
        self.inference_seconds = 0.0
        self.unreachable_penalty = unreachable_penalty
        self.unavailable_language = unavailable_language
        self.gatherers: dict[int, Callable[[np.ndarray], np.ndarray]] = {}
        language = model.features.language
        self.embeddings, self.rules, self.language = (
            embeddings,
            rules,
            language,
        )
        self.encoder = PairFeatureAssembler(language)
        self.flags = torch.from_numpy(encode_rule_flags(rules)).unsqueeze(0)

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
        self, predict: Callable[[np.ndarray, int], np.ndarray], word_ids: dict[str, int]
    ) -> None:
        """Store CPU predictions and the exported word mapping without database access."""
        self.predict, self.word_ids = predict, word_ids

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

        return CallableHeuristic(score_words)


class BoundMemoryLookup(NamedTuple):
    """Read an already projected igraph graph under its original traversal constraints."""

    graph: ig.Graph
    words: list[str]
    word_ids: dict[str, int]
    constraints: LinkLookupConstraints
    observe: Callable[[int], None]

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


class MemoryLookup:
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
        self.constraints, self.observe = constraints, observe

    def bind_constraints(self, rules: EdgeConstraints) -> BoundLinkLookup:
        """Return a reader only when its graph projection matches the requested masks."""
        bound = LinkLookupConstraints.from_rules(rules, self.constraints.edge_direction)
        if bound != self.constraints:
            raise ValueError(
                "Memory graph projection differs from the requested rules."
            )
        return BoundMemoryLookup(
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
    mode: str,
    seconds: float,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
    observer: Callable[[np.ndarray], None] | None = None,
    *,
    lookup_constraints: LinkLookupConstraints | None = None,
) -> dict[str, object]:
    """Measure the production engine through the shared benchmark runner.

    The supplied graph is already projected into the requested traversal direction.
    Numerical heuristic and expansion observers remain local to this query; model
    selection and teacher collection share exactly the production frontier logic.
    """
    from search_agent.search.benchmark import (
        BenchmarkCase,
        BenchmarkTelemetry,
        measure_query,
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

    # Bind ordinary providers; the generalized engine has no database dependency.
    lookup = MemoryLookup(graph, words, word_ids, constraints, record_expansion)
    scorer = make_policy_scorer(ArrayHeuristic(observe_and_score, word_ids), policy)
    if mode == "regular":
        search = GeneralisedShortestPathSearch.one_way(
            scorer,
            link_lookup=lookup,
            max_cost=float("inf"),
            solution_callback=record_solution,
        )
    elif mode == "collide":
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

    async def operation(
        case: BenchmarkCase,
    ) -> RegularSearchResult | CollideSearchResult | None:
        """Run one configured search and interpret its paths according to the game objective."""
        result = await search.search(
            case.start, case.target, constraints, budget, timeout_seconds=seconds
        )
        return (
            (result.regular_result() if mode == "regular" else result.collide_result())
            if result
            else None
        )

    async def validate(
        case: BenchmarkCase, result: RegularSearchResult | CollideSearchResult
    ) -> bool:
        """Check returned moves against the exact projected graph outside the measured operation."""
        del case
        paths = (
            (result.start_path, result.target_path)
            if isinstance(result, CollideSearchResult)
            else (result.start_path,)
        )
        return all(
            graph.are_adjacent(word_ids[left], word_ids[right])
            for path in paths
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
        identifier=f"{source}-{target}-{mode}",
        start=words[source],
        target=words[target],
        mode=mode,
        constraints=constraints,
    )
    measurement = await measure_query(
        case,
        operation,
        algorithm="offline",
        telemetry=telemetry,
        validate_path=validate,
    )
    return {
        "first_solution_seconds": measurement.first_solution_seconds,
        "scored_words": measurement.scored_words,
        "success": measurement.success,
        "length": measurement.length,
        "expansions": measurement.expansions,
        "seconds": measurement.elapsed_seconds,
        "feature_seconds": measurement.feature_seconds,
        "inference_seconds": measurement.inference_seconds,
        "error": measurement.error,
    }
