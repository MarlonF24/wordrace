"""Assign priorities to discovered word paths before graph search expands them.

A scorer decides which queued path to try first; it does not supply graph edges.
Smaller numeric scores are processed first. A heuristic estimates remaining
cost from a candidate word to a target, while an informed scorer can add the
cost already spent reaching the candidate.

bind_target prepares the target and any model-specific inputs once, then returns an
async function accepting batches of SearchNode values. Learned/semantic scores
normally guide ordering only: declaring is_admissible is a caller promise that
estimates never exceed true remaining cost, not a check performed by this module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Collection
from typing import TYPE_CHECKING, NamedTuple, final

import numpy as np
from jaxtyping import Float
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import (
    Embeddings,
)
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.features.embeddings import (
    get_semantic_embedding,
    get_semantic_embeddings,
)

if TYPE_CHECKING:
    from search_agent.search.deep_learn.serving.predictor import WordPairPredictor


type SimilarityFunc = Callable[
    [Float[np.ndarray, "... dims"], Float[np.ndarray, "... dims"]],
    Float[np.ndarray, " ..."],
]
type NodeScores = dict[SearchNode, float]
type TargetBoundScorer = Callable[[Collection[SearchNode]], Awaitable[NodeScores]]


COSINE_NORM_EPSILON = 1e-12


async def get_graph_embeddings(
    session: AsyncSession,
    word: str,
) -> Float[np.ndarray, " dims"] | None:
    """Reserve the graph-embedding heuristic interface.

    Args:
        session: Session available to a future graph-embedding implementation.
        word: Word whose graph embedding would be fetched.

    Raises:
        NotImplementedError: Graph embeddings are not implemented.
    """
    del session, word
    raise NotImplementedError(
        "Graph-based heuristics are not implemented. A future embedder could "
        "learn graph structure rather than word semantics."
    )


_GLOBAL_MEAN_CACHE: dict[int, Float[np.ndarray, " dims"]] = {}


async def get_global_mean(
    session: AsyncSession,
    sample_limit: int = 1000,
) -> Float[np.ndarray, " dims"]:
    """Return a cached mean over a bounded sample of stored embeddings.

    Args:
        session: Async SQLAlchemy session used on the first request for a
            given sample size.
        sample_limit: Maximum number of embedding rows included in the mean.

    Returns:
        Mean embedding vector cached by ``sample_limit``.
    """
    if sample_limit not in _GLOBAL_MEAN_CACHE:
        result = await session.execute(select(Embeddings.embedding).limit(sample_limit))
        _GLOBAL_MEAN_CACHE[sample_limit] = np.mean(
            np.asarray(result.scalars().all(), dtype=np.float32),
            axis=0,
        )
    return _GLOBAL_MEAN_CACHE[sample_limit]


class SearchNode(NamedTuple):
    """Store a word reached during search and the path used to reach it.

    A new path to the same word creates another node. Following ``parent``
    references reconstructs this particular path back to its initial word.

    Attributes:
        word: Dictionary word reached by this path.
        cost: Sum of move costs from the initial word.
        depth: Number of moves from the initial word.
        parent: Previous node on this path, or ``None`` for the initial word.
    """

    word: str
    cost: float
    depth: int
    parent: SearchNode | None = None

    @property
    def path(self) -> tuple[str, ...]:
        """Return the complete root-to-node word path."""
        words: list[str] = []
        node: SearchNode | None = self
        while node is not None:
            words.append(node.word)
            node = node.parent
        return tuple(reversed(words))


class Scorer(ABC):
    """Assign priorities that determine which candidate paths are searched first.

    Lower scores are searched first. Bind the target once per search, then use
    the returned callable to score groups of candidate nodes against that target.
    """

    @abstractmethod
    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Prepare scoring for one fixed target.

        Args:
            target: Target node reused across scored batches.
            session: Database session available to scorer preparation.
            edge_constraints: Edge settings that may contribute scorer
                features.

        Returns:
            Batch scorer accepting only candidate nodes.
        """

    @property
    def options_display(self) -> list[str]:
        """Return short option strings used in search displays."""
        return []

    @property
    def is_regular_lower_bound(self) -> bool:
        """Return whether priorities lower-bound regular solution cost."""
        return False

    def __repr__(self) -> str:
        """Return the scorer name and its configured options."""
        options = (
            f" ({', '.join(self.options_display)})" if self.options_display else ""
        )
        return f"{self.__class__.__name__}{options}"


class UninformedScorer(Scorer):
    """Score nodes without inspecting the target or graph settings."""

    @abstractmethod
    def score_node(self, node: SearchNode) -> float:
        """Return the expansion priority for one node."""

    async def score_nodes(
        self,
        nodes: Collection[SearchNode],
    ) -> NodeScores:
        """Calculate priorities for nodes without consulting a target or database.

        Args:
            nodes: Candidate SearchNode paths to pass through score_node.

        Returns:
            One numeric priority per supplied node.
        """
        return {node: self.score_node(node) for node in nodes}

    @final
    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Return this scorer's target-independent batch function.

        Args:
            target: Fixed endpoint required by Scorer's interface; unused here.
            session: Search database session; unused by uninformed priorities.
            edge_constraints: Game rules; unused because priority depends only on the
                node.

        Returns:
            Async score_nodes function for the current search operation.
        """
        del target, session, edge_constraints
        return self.score_nodes


class UniformCostScorer(UninformedScorer):
    """Expand nodes in ascending accumulated-cost order."""

    def score_node(self, node: SearchNode) -> float:
        """Return the node's accumulated transition cost."""
        return node.cost

    @property
    def is_regular_lower_bound(self) -> bool:
        """Return that accumulated cost lower-bounds every completion."""
        return True


class RandomScorer(UninformedScorer):
    """Expand nodes according to independent random priorities."""

    def score_node(self, node: SearchNode) -> float:
        """Return a random priority, ignoring node content."""
        del node
        return float(np.random.rand())


class DepthBasedScorer(UninformedScorer):
    """Convert search-node path depth into an expansion priority."""

    @final
    def score_node(self, node: SearchNode) -> float:
        """Return the configured priority for the node's depth."""
        return self.score_depth(node.depth)

    @abstractmethod
    def score_depth(self, depth: int) -> float:
        """Return the priority assigned to one path depth."""


class BreadthFirstScorer(DepthBasedScorer):
    """Expand shallow nodes before deep nodes."""

    def score_depth(self, depth: int) -> float:
        """Return increasing priority as depth increases."""
        return float(depth)


class DepthFirstScorer(DepthBasedScorer):
    """Expand deep nodes before shallow nodes."""

    def score_depth(self, depth: int) -> float:
        """Return decreasing priority as depth increases."""
        return -float(depth)


class Heuristic(Scorer):
    """Provide target-dependent estimates to a queue-ordering strategy.

    Attributes:
        is_admissible: Whether the caller guarantees every estimate is at most the
            true remaining regular-route cost. False is appropriate for learned
            predictions and semantic similarity. This flag does not validate scores.
    """

    def __init__(self, is_admissible: bool = False):
        """Configure the regular-search lower-bound declaration.

        Args:
            is_admissible: Whether every estimate is guaranteed not to exceed
                the true remaining regular-search cost.
        """
        super().__init__()
        self.is_admissible = is_admissible


def cosine_similarity(
    nodes: Float[np.ndarray, "... dims"],
    target: Float[np.ndarray, " dims"],
) -> Float[np.ndarray, " ..."]:
    """Measure the alignment of each candidate meaning vector with the target.

    Args:
        nodes: Two-dimensional array with one candidate embedding per row.
        target: One target vector with the same number of columns.

    Returns:
        Similarity per row: aligned nonzero vectors approach 1, opposite directions
        approach -1. A small denominator offset prevents division by zero.
    """
    # Compare vector direction rather than raw vector magnitude.
    dot_products = np.dot(nodes, target)
    norms = np.linalg.norm(nodes, axis=1) * np.linalg.norm(target)
    return dot_products / (norms + COSINE_NORM_EPSILON)


def negative_euclidean_distance(
    nodes: Float[np.ndarray, "... dims"],
    target: Float[np.ndarray, " dims"],
) -> Float[np.ndarray, " ..."]:
    """Use the negative straight-line gap between embeddings as a similarity.

    Args:
        nodes: Candidate embedding matrix, one vector per row.
        target: Target vector broadcast against those rows.

    Returns:
        Negative L2 distance for each row, so closer vectors have larger values.
        EmbeddingSimilarityHeuristic negates this again to obtain queue costs.
    """
    return -np.linalg.norm(nodes - target, axis=1)


class EmbeddingSimilarityHeuristic(Heuristic):
    """Order words by negating their semantic similarity to a fixed target.

    An embedding is the stored numeric representation of word meaning. Similarity
    is not an exact dictionary-link distance and supplies no shortest-path guarantee.

    Attributes:
        similarity_func: Vectorized function taking candidate vectors and one target
            vector. Larger returned values must mean greater similarity.
        use_global_mean: Subtract a cached database-sample mean from both endpoint
            vectors before comparison, when true.
        not_found_value: Score for a candidate without a stored embedding, normally
            infinity so other queued words are preferred.
        is_admissible: Lower-bound promise inherited from Heuristic, false by default.
    """

    def __init__(
        self,
        similarity_func: SimilarityFunc = cosine_similarity,
        use_global_mean: bool = False,
        not_found_value: float = float("inf"),
        is_admissible: bool = False,
    ):
        """Configure semantic-embedding scoring.

        Args:
            similarity_func: Vectorized similarity function whose larger raw
                values represent stronger similarity.
            use_global_mean: Whether to center embeddings around a sampled mean.
            not_found_value: Cost assigned to missing node embeddings.
            is_admissible: Whether scores lower-bound regular remaining cost.
        """
        super().__init__(is_admissible=is_admissible)
        self.similarity_func = similarity_func
        self.use_global_mean = use_global_mean
        self.not_found_value = not_found_value

    @property
    def options_display(self) -> list[str]:
        """Return similarity options used in search displays."""
        return [
            self.similarity_func.__name__,
            f"GlobalMean: {self.use_global_mean}",
        ]

    async def _prepare_embedding(
        self,
        session: AsyncSession,
        word: str,
        global_mean: Float[np.ndarray, " dims"] | None,
    ) -> Float[np.ndarray, " dims"]:
        """Read the target's vector and optionally subtract a centering vector.

        Args:
            session: Open database session containing ml.embeddings.
            word: Target dictionary key whose embedding must exist.
            global_mean: Vector to subtract, or None to retain the stored vector.

        Returns:
            Float32 target vector prepared for repeated similarity comparisons.
        """
        # Prepare one float32 target vector for repeated candidate comparisons.
        embedding = np.asarray(
            await get_semantic_embedding(session, word),
            dtype=np.float32,
        )
        return embedding - global_mean if global_mean is not None else embedding

    async def _score_nodes(
        self,
        nodes: Collection[SearchNode],
        target: SearchNode,
        target_embedding: Float[np.ndarray, " dims"],
        global_mean: Float[np.ndarray, " dims"] | None,
        session: AsyncSession,
    ) -> NodeScores:
        """Score one node batch against a prepared target embedding.

        Args:
            nodes: Discovered path versions to score.
            target: Target node whose word receives an exact zero score.
            target_embedding: Prepared target vector.
            global_mean: Optional centering vector applied to node embeddings.
            session: Database session used to fetch node embeddings.

        Returns:
            Score for every supplied node, including configured missing-value
            scores when an embedding is unavailable.
        """
        if not nodes:
            return {}

        words = {node.word for node in nodes}
        word_scores = {word: self.not_found_value for word in words}
        rows = await get_semantic_embeddings(session, words)

        if rows:
            found_words, found_embeddings = zip(*rows)
            embeddings = np.asarray(
                found_embeddings,
                dtype=np.float32,
            )
            if global_mean is not None:
                embeddings = embeddings - global_mean

            similarities = self.similarity_func(embeddings, target_embedding)
            word_scores.update(
                {
                    word: -float(similarity)
                    for word, similarity in zip(found_words, similarities)
                }
            )

        word_scores[target.word] = 0.0
        return {node: word_scores[node.word] for node in nodes}

    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Prepare one semantic target and reuse it across candidate batches.

        Args:
            target: SearchNode whose word defines the semantic comparison endpoint.
            session: Open database session reused by the returned scorer's vector reads.
            edge_constraints: Game-rule argument required by Scorer; unused because this
                heuristic compares word meaning without inspecting allowed graph edges.

        Returns:
            Async scorer mapping each supplied SearchNode to a numeric priority.
        """
        del edge_constraints
        global_mean = await get_global_mean(session) if self.use_global_mean else None
        target_embedding = await self._prepare_embedding(
            session,
            target.word,
            global_mean,
        )

        async def score_nodes(
            nodes: Collection[SearchNode],
        ) -> NodeScores:
            """Score nodes using the target prepared by bind_target.

            Args:
                nodes: Discovered path versions whose word vectors should be compared.

            Returns:
                One numeric score per node, including missing-embedding fallback scores.
            """
            return await self._score_nodes(
                nodes,
                target,
                target_embedding,
                global_mean,
                session,
            )

        return score_nodes


class LearnedCostHeuristic(Heuristic):
    """Convert word-pair predictions into priorities for discovered paths.

    Attributes:
        predictor: Prepared object that accepts words and game rules. Its caller
            selects and loads the model before constructing this heuristic.
        not_found_value: Priority for words omitted by the predictor.
        unreachable_penalty: Cost added in proportion to predicted unreachability.
        is_admissible: Caller promise that scores lower-bound true remaining cost.
            Learned predictions do not establish this property themselves.
    """

    def __init__(
        self,
        predictor: WordPairPredictor,
        not_found_value: float = float("inf"),
        unreachable_penalty: float = 0.0,
        is_admissible: bool = False,
    ) -> None:
        """Set the prediction provider and the rule for converting its outputs to costs.

        Args:
            predictor: Object returning distances and reachability for word pairs.
                Use SavedWordPredictor.load at the application's construction point
                when the model is stored in a weight file or serving manifest.
            not_found_value: Priority when required prediction inputs are unavailable.
            unreachable_penalty: Multiplier of one minus the reachability probability.
                Zero uses the distance estimate alone.
            is_admissible: Whether the caller guarantees that the complete score
                never exceeds the true remaining distance. Defaults to False.
        """
        super().__init__(is_admissible=is_admissible)
        self.predictor = predictor
        self.not_found_value = not_found_value
        self.unreachable_penalty = unreachable_penalty

    @property
    def options_display(self) -> list[str]:
        """Identify the prediction provider and reachability contribution."""
        return [
            type(self.predictor).__name__,
            f"UnreachablePenalty: {self.unreachable_penalty}",
        ]

    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Prepare one target and assign its word predictions to supplied path nodes.

        Duplicate path nodes for a word share one prediction. The target receives
        zero even when its prediction inputs are unavailable.
        """
        # Prepare the prediction provider once for all batches in this search.
        predict = await self.predictor.bind_target(
            target.word, session, edge_constraints
        )

        async def score_nodes(nodes: Collection[SearchNode]) -> NodeScores:
            """Convert remaining distances and reachability into path priorities."""
            if not nodes:
                return {}

            # Clip distances because the estimated number of moves cannot be negative.
            predictions = await predict({node.word for node in nodes})
            scores = {
                word: max(0.0, result.distance)
                + self.unreachable_penalty * (1.0 - result.reachable_probability)
                for word, result in predictions.items()
            }
            scores[target.word] = 0.0
            return {node: scores.get(node.word, self.not_found_value) for node in nodes}

        return score_nodes


class InformedScorer(Scorer):
    """Combine already-spent path costs with a target-dependent estimate.

    Attributes:
        heuristic: Heuristic supplying the remaining-cost estimate. Subclasses choose
            whether to use that estimate alone or combine it with accumulated costs.
    """

    def __init__(self, heuristic: Heuristic):
        """Store the estimate provider used by this priority formula.

        Args:
            heuristic: Target-dependent scorer to prepare and call for each candidate
                batch.
        """
        self.heuristic = heuristic

    @abstractmethod
    def combine_score(
        self,
        node: SearchNode,
        target: SearchNode,
        heuristic_score: float,
    ) -> float:
        """Calculate the subclass's final queue priority for one path.

        Args:
            node: Candidate path, including its accumulated cost and depth.
            target: Fixed scoring endpoint and its path cost, usually zero for a root.
            heuristic_score: Prepared heuristic's estimate for node relative to target.

        Returns:
            Numeric priority; smaller values are expanded first.
        """

    def _combine_scores(
        self,
        nodes: Collection[SearchNode],
        target: SearchNode,
        heuristic_scores: NodeScores,
    ) -> NodeScores:
        """Apply this scorer's priority formula to each prepared heuristic result.

        Args:
            nodes: Candidate path versions to include in the result.
            target: Endpoint shared by all comparisons in this batch.
            heuristic_scores: Mapping containing an estimate for every supplied node.

        Returns:
            NodeScores with final queue priorities, preserving each path version as a
            key.
        """
        return {
            node: self.combine_score(
                node,
                target,
                heuristic_scores[node],
            )
            for node in nodes
        }

    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Prepare the heuristic once and wrap its outputs in the priority formula.

        Args:
            target: Fixed endpoint to which candidate words are compared.
            session: Database session available to the heuristic's preparation and
                reads.
            edge_constraints: Rules supplied to heuristics that encode graph settings.

        Returns:
            Async batch scorer producing final queue priorities rather than raw
            estimates.
        """
        heuristic_scorer = await self.heuristic.bind_target(
            target,
            session,
            edge_constraints,
        )

        async def score_nodes(
            nodes: Collection[SearchNode],
        ) -> NodeScores:
            """Obtain heuristic scores, then add the configured path-cost terms.

            Args:
                nodes: Candidate path versions ordered for one scoring batch.

            Returns:
                One final expansion priority per node.
            """
            heuristic_scores = await heuristic_scorer(nodes)
            return self._combine_scores(
                nodes,
                target,
                heuristic_scores,
            )

        return score_nodes

    @property
    def options_display(self) -> list[str]:
        """Return the configured heuristic for search displays."""
        return [f"Heuristic: {self.heuristic}"]


class GreedyScorer(InformedScorer):
    """Prioritize nodes using only their heuristic estimate."""

    def combine_score(
        self,
        node: SearchNode,
        target: SearchNode,
        heuristic_score: float,
    ) -> float:
        """Use only the remaining-cost estimate, ignoring how far the path has traveled.

        Args:
            node: Candidate path; its accumulated cost is intentionally unused.
            target: Fixed comparison endpoint; unused in this formula.
            heuristic_score: Estimate returned unchanged as the expansion priority.
        """
        del node, target
        return heuristic_score


class AStarScorer(InformedScorer):
    """Order paths by accumulated cost plus a weighted remaining-cost estimate.

    Attributes:
        heuristic: Estimate provider inherited from InformedScorer.
        heuristic_weight: Nonnegative multiplier of its score. Larger weights favor
            the estimate more strongly; zero removes its effect on queue ordering.

    The formula is node.cost + target.cost + heuristic_weight * estimate. The fixed
    opposite-root target normally has zero cost. A regular-search lower-bound
    promise requires an admissible heuristic and a weight no greater than one.
    """

    def __init__(
        self,
        heuristic: Heuristic,
        heuristic_weight: float = 1.0,
    ):
        """Configure A-star scoring.

        Args:
            heuristic: Remaining-cost estimate used for node ordering.
            heuristic_weight: Multiplier applied to the heuristic component.
        """
        if heuristic_weight < 0:
            raise ValueError("heuristic_weight must be non-negative.")
        super().__init__(heuristic)
        self.heuristic_weight = heuristic_weight

    def combine_score(
        self,
        node: SearchNode,
        target: SearchNode,
        heuristic_score: float,
    ) -> float:
        """Calculate accumulated lane costs plus the weighted remaining estimate.

        Args:
            node: Candidate path whose already-spent cost is included.
            target: Scoring endpoint whose accumulated cost is also included.
            heuristic_score: Remaining-cost estimate before heuristic_weight is applied.

        Returns:
            node.cost + target.cost + heuristic_weight * heuristic_score.
        """
        return node.cost + target.cost + self.heuristic_weight * heuristic_score

    @property
    def is_regular_lower_bound(self) -> bool:
        """Return whether priorities lower-bound regular solution cost."""
        return self.heuristic.is_admissible and self.heuristic_weight <= 1.0

    @property
    def options_display(self) -> list[str]:
        """Return heuristic and weight options for search displays."""
        return [
            *super().options_display,
            f"HeuristicWeight: {self.heuristic_weight}",
            f"RegularLowerBound: {self.is_regular_lower_bound}",
        ]
