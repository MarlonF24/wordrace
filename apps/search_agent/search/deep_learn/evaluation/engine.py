"""Evaluate general models on new targets, unseen masks and actual two-lane searches."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from itertools import pairwise

import numpy as np
import torch
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.search.contracts import (
    CollideSearchPolicy,
    CollideSearchResult,
    EdgeConstraints,
    SearchPolicy,
)
from search_agent.search.deep_learn.features.assembly import PairFeatureAssembler
from search_agent.search.deep_learn.features.graph.lookup import (
    GraphFeatures,
)
from search_agent.search.deep_learn.features.rules import encode_rule_flags
from search_agent.search.deep_learn.models.common import CostModel
from search_agent.search.deep_learn.models.outputs import INFERENCE_BATCH_SIZE
from search_agent.search.scoring import (
    Heuristic,
    NodeScores,
    SearchNode,
    TargetBoundScorer,
    make_policy_scorer,
)
from search_agent.search.search import (
    GeneralisedShortestPathSearch,
    SearchEdge,
)

# Reuse the immutable default when callers leave search ordering unspecified.
DEFAULT_SEARCH_POLICY = SearchPolicy()


class VertexHeuristic:
    """Score exported vertex IDs with identical numerical encoding to word serving."""

    def __init__(
        self,
        model: CostModel,
        graph_features: GraphFeatures,
        embeddings: np.ndarray,
        rules: EdgeConstraints,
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
        super().__init__(is_admissible=False)
        self.predict, self.word_ids = predict, word_ids

    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Bind a root ID while leaving masks inside the prepared numerical predictor."""
        target_id = self.word_ids[target.word]

        async def score(nodes: Collection[SearchNode]) -> NodeScores:
            """Return one remaining-cost estimate for each discovered path."""
            selected = list(nodes)
            values = self.predict(
                np.array(
                    [self.word_ids[node.word] for node in selected], dtype=np.int64
                ),
                target_id,
            )
            return dict(zip(selected, map(float, values)))

        return score


async def search_case(
    graph,
    words: list[str],
    word_ids: dict[str, int],
    source: int,
    target: int,
    heuristic,
    budget: int,
    mode: str,
    seconds: float,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
    observer: Callable[[np.ndarray], None] | None = None,
) -> dict[str, object]:
    """Use the production search engine with memory edges, budgets and an exact oracle.

    The cost ceiling follows the expansion budget rather than silently excluding
    routes longer than seven moves. Collide uses the real two-outgoing-lane search.
    """
    # Share one time and expansion budget across all lanes of this query.
    started = time.perf_counter()
    expanded = 0
    scored_words = 0
    first_solution_seconds: float | None = None

    async def read_links(
        requested, session: AsyncSession, edge_constraints: EdgeConstraints
    ):
        """Read edges from the already-filtered graph and record requested expansions.

        Session and constraints follow the public lookup contract. This graph
        already contains exactly the links permitted for the evaluated rule case."""
        nonlocal expanded
        expanded += len(requested)
        return {
            word: tuple(
                SearchEdge(words[node])
                for node in graph.neighbors(word_ids[word], mode="out")
            )
            for word in requested
        }

    # Use the production engine with a ceiling above the allowed expansions.
    def record_solution() -> None:
        """Record first-solution latency independently of subsequent path refinement."""
        nonlocal first_solution_seconds
        if first_solution_seconds is None:
            first_solution_seconds = time.perf_counter() - started

    def observe_and_score(sources: np.ndarray, goal: int) -> np.ndarray:
        """Expose candidates to dataset collection before calculating their queue scores."""
        nonlocal scored_words
        scored_words += len(sources)
        if observer is not None:
            observer(sources)
        return heuristic(sources, goal)

    scorer = make_policy_scorer(ArrayHeuristic(observe_and_score, word_ids), policy)
    regular_search = GeneralisedShortestPathSearch.one_way(
        scorer,
        max_cost=budget + 1,
        solution_observer=record_solution,
        link_lookup=read_links,
    )
    collide_search = GeneralisedShortestPathSearch.collide(
        scorer,
        max_cost=budget + 1,
        solution_observer=record_solution,
        link_lookup=read_links,
        alternate_lanes=policy.alternate_lanes
        if isinstance(policy, CollideSearchPolicy)
        else False,
    )
    if mode == "regular":
        solution = await regular_search.search(
            words[source],
            words[target],
            max_expansions=budget,
            timeout_seconds=seconds,
        )
        solution = solution.regular_result() if solution is not None else None
    else:
        solution = await collide_search.search(
            words[source],
            words[target],
            max_expansions=budget,
            timeout_seconds=seconds,
        )

        solution = solution.collide_result() if solution is not None else None

    # Validate complete routes against the same filtered graph used by the reader.
    length = None
    if solution is not None:
        paths = [solution.start_path]
        if isinstance(solution, CollideSearchResult):
            paths.append(solution.target_path)
        length = sum(len(path) - 1 for path in paths)
        if any(
            not graph.are_adjacent(word_ids[left], word_ids[right])
            for path in paths
            for left, right in pairwise(path)
        ):
            raise ValueError("Search returned a route containing an illegal move.")
    return {
        "first_solution_seconds": first_solution_seconds,
        "scored_words": scored_words,
        "success": solution is not None,
        "length": length,
        "expansions": expanded,
        "seconds": time.perf_counter() - started,
    }
