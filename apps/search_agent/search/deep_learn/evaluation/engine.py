"""Evaluate general models on new targets, unseen masks and actual two-lane searches."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from itertools import pairwise

import numpy as np
import torch
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints, SearchPolicy
from search_agent.search.deep_learn.features.encoding import PairInputEncoder
from search_agent.search.deep_learn.features.lookup import (
    GraphFeatureLookup,
)
from search_agent.search.deep_learn.models.outputs import InferenceModel
from search_agent.search.deep_learn.serving.predictor import PREDICTION_BATCH_SIZE
from search_agent.search.scoring import (
    Heuristic,
    NodeScores,
    SearchNode,
    TargetBoundScorer,
    make_policy_scorer,
)
from search_agent.search.search import (
    GeneralizedShortestPathSearch,
    NodePair,
    SearchEdge,
)

# Reuse the immutable default when callers leave search ordering unspecified.
DEFAULT_SEARCH_POLICY = SearchPolicy()


class VertexHeuristic:
    """Score exported vertex IDs with identical numerical encoding to word serving."""

    def __init__(
        self,
        model: InferenceModel,
        features: GraphFeatureLookup | None,
        embeddings: np.ndarray,
        rules: EdgeConstraints,
        unreachable_penalty: float = 0,
        unavailable_language: bool = False,
    ) -> None:
        """Bind prepared model/tables without reopening artifacts for each query."""
        self.features, self.model = features, model
        self.unreachable_penalty = unreachable_penalty
        self.unavailable_language = unavailable_language
        self.gatherers: dict[int, Callable[[np.ndarray], np.ndarray]] = {}
        language = model.features.language != "none"
        self.embeddings, self.rules, self.language = (
            embeddings,
            rules,
            language,
        )
        self.encoder = PairInputEncoder(language)
        self.flags = torch.tensor(
            [
                [
                    float(rules.lemmatized),
                    *(
                        float(field in rules.available_lexical_fields)
                        for field in SelectableLexicalKey
                    ),
                    *(float(pos in rules.available_pos) for pos in WinkPosTag),
                ]
            ]
        )

    def __call__(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Limit each numerical prediction batch to the same size used in serving."""
        values = np.empty(len(sources), dtype=np.float32)
        for start in range(0, len(sources), PREDICTION_BATCH_SIZE):
            section = slice(start, start + PREDICTION_BATCH_SIZE)
            values[section] = self._batch(sources[section], target)
        return values

    @torch.inference_mode()
    def _batch(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Estimate remaining costs without pruning a legal move on model confidence."""
        if not len(sources):
            return np.empty(0, dtype=np.float32)
        source = torch.empty((len(sources), 0))
        target_tensor = source
        if self.language:
            source = torch.from_numpy(
                np.nan_to_num(self.embeddings[sources], nan=0, posinf=0, neginf=0)
            )
            target_tensor = torch.from_numpy(
                np.nan_to_num(self.embeddings[target], nan=0, posinf=0, neginf=0)
            ).expand_as(source)
        graph = torch.empty((len(sources), 0))
        if self.features:
            gather = self.gatherers.get(target)
            if gather is None:
                gather = self.features.bind_target(target, self.rules)
                self.gatherers[target] = gather
            graph = torch.from_numpy(gather(sources))
        result = self.model.predict(
            self.encoder(
                source, target_tensor, self.flags.expand(len(sources), -1), graph
            )
        )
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
            """Return one remaining-distance estimate for each discovered path."""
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

    async def read_links(requested):
        """Return legal graph edges while enforcing one shared operation budget."""
        nonlocal expanded
        remaining = max(0, budget - expanded)
        selected = requested[:remaining]
        if time.perf_counter() - started >= seconds:
            return {}, True
        expanded += len(selected)
        edges = {
            word: tuple(
                SearchEdge(words[node])
                for node in graph.neighbors(word_ids[word], mode="out")
            )
            for word in selected
        }
        return edges, len(selected) < len(requested)

    # Use the production engine with a ceiling above the allowed expansions.
    def record_solution() -> None:
        """Record first-solution latency independently of subsequent path refinement."""
        nonlocal first_solution_seconds
        if first_solution_seconds is None:
            first_solution_seconds = time.perf_counter() - started

    def observe_and_score(sources: np.ndarray, goal: int) -> np.ndarray:
        """Expose candidates to dataset collection before calculating their priorities."""
        nonlocal scored_words
        scored_words += len(sources)
        if observer is not None:
            observer(sources)
        return heuristic(sources, goal)

    scorer = make_policy_scorer(ArrayHeuristic(observe_and_score, word_ids), policy)
    search = GeneralizedShortestPathSearch(
        scorer=scorer,
        max_cost=budget + 1,
        balance_collide_lanes=policy.balance_collide_lanes,
        solution_observer=record_solution,
    )
    roots = NodePair(SearchNode(words[source], 0, 0), SearchNode(words[target], 0, 0))
    async with AsyncSession() as session:
        target_scores = await scorer.bind_target(
            roots.target, session, EdgeConstraints()
        )
        if mode == "regular":
            solution = await search._search_regular(
                roots.start, words[target], read_links, target_scores
            )
            length = len(solution.path) - 1 if solution else None
        else:
            source_scores = await scorer.bind_target(
                roots.start, session, EdgeConstraints()
            )
            solution = await search._search_collide(
                roots, read_links, target_scores, source_scores
            )
            length = solution.start.depth + solution.target.depth if solution else None
    # Validate complete routes against the same filtered graph used by the reader.
    if solution is not None:
        paths = (
            [solution.path]
            if isinstance(solution, SearchNode)
            else [solution.start.path, solution.target.path]
        )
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
