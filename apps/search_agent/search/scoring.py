"""Assign priorities to discovered word paths before graph search expands them.

A scorer decides which queued path to try first; it does not supply graph edges.
Smaller numeric scores are processed first. A heuristic estimates remaining
cost from a candidate word to a target, while an informed scorer can add the
cost already spent reaching the candidate.

bind_target prepares the target's vectors and game flags once, then returns an
async function accepting batches of SearchNode values. Learned/semantic scores
normally guide ordering only: declaring is_admissible is a caller promise that
estimates never exceed true remaining cost, not a check performed by this module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, final

from jaxtyping import Float
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import torch as t

from search_agent.db import (
    Embeddings,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
    SelectableLexicalKey,
    WinkPosTag,
)
from search_agent.logger import logger
from search_agent.search.contracts import EdgeConstraints

if TYPE_CHECKING:
    from search_agent.search.deep_learn.cost_model import CostApproximation


type SimilarityFunc = Callable[
    [Float[np.ndarray, "... dims"], Float[np.ndarray, "... dims"]],
    Float[np.ndarray, "..."],
]
type NodeScores = dict[SearchNode, float]
type TargetBoundScorer = Callable[[Collection[SearchNode]], Awaitable[NodeScores]]


FILE_DIR = Path(__file__).parent
COSINE_NORM_EPSILON = 1e-12
LEARNED_COST_MODEL_PATH = FILE_DIR / "deep_learn" / "models" / "best_CostApproximation.pt"


async def get_semantic_embedding(
    session: AsyncSession,
    word: str,
) -> Float[np.ndarray, "dims"]:
    """Return the stored semantic embedding for one word.

    Args:
        session: Async SQLAlchemy session.
        word: Dictionary word whose embedding should be fetched.

    Returns:
        The word's embedding vector.
    """
    result = await session.execute(
        select(Embeddings.embedding).where(Embeddings.word == word)
    )
    return result.scalar_one()


async def get_semantic_embeddings(
    session: AsyncSession,
    words: Collection[str],
):
    """Return stored word and embedding rows for a search-node collection.

    Args:
        session: Async SQLAlchemy session.
        words: Dictionary words whose embeddings should be fetched.

    Returns:
        SQLAlchemy rows containing each found word and embedding.
    """
    result = await session.execute(
        select(Embeddings.word, Embeddings.embedding).where(Embeddings.word.in_(words))
    )
    return result.tuples().all()


async def get_graph_embeddings(
    session: AsyncSession,
    word: str,
) -> Float[np.ndarray, "dims"] | None:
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


_GLOBAL_MEAN_CACHE: dict[int, Float[np.ndarray, "dims"]] = {}


async def get_global_mean(
    session: AsyncSession,
    sample_limit: int = 1000,
) -> Float[np.ndarray, "dims"]:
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
        options = f" ({', '.join(self.options_display)})" if self.options_display else ""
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
    target: Float[np.ndarray, "dims"],
) -> Float[np.ndarray, "..."]:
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
    target: Float[np.ndarray, "dims"],
) -> Float[np.ndarray, "..."]:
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
        global_mean: Float[np.ndarray, "dims"] | None,
    ) -> Float[np.ndarray, "dims"]:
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
        target_embedding: Float[np.ndarray, "dims"],
        global_mean: Float[np.ndarray, "dims"] | None,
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
    """Use the serving baseline network to estimate remaining directed move count.

    The network receives stored endpoint vectors and game-rule flags. Negative
    predictions are clipped to zero; an optional reachability penalty changes queue
    ordering without discarding a word outright.

    Attributes:
        model_path: Plain serving-baseline state-dict file loaded by
            cost_model.CostApproximation.load_model, not an experiment bundle.
        device: PyTorch device for model weights and feature batches.
        not_found_value: Candidate score when its word has no stored embedding.
        unreachable_penalty: Added cost times predicted unreachability probability.
            Zero ignores the classifier when ordering search work.
        is_admissible: Caller-supplied lower-bound promise inherited from Heuristic.
            Learned estimates do not establish this guarantee themselves.
        model: Loaded CostApproximation instance, or None until first use.
        _lexical_field_to_index: Enum-order mapping used by the shared feature layout.
        _pos_to_index: Corresponding mapping for contextual Wink token tags.
    """

    _lexical_field_to_index = {
        lexical_field: index for index, lexical_field in enumerate(SelectableLexicalKey)
    }
    _pos_to_index = {pos: index for index, pos in enumerate(WinkPosTag)}

    def __init__(
        self,
        model_path: Path | str = LEARNED_COST_MODEL_PATH,
        device: Literal["cpu", "cuda"] = "cpu",
        not_found_value: float = float("inf"),
        unreachable_penalty: float = 0.0,
        is_admissible: bool = False,
    ):
        """Configure lazy loading and scoring with the deployed baseline architecture.

        Args:
            model_path: Plain tensor-weight file accepted by
                CostApproximation.load_model.
                Full Lightning checkpoints and models.export_model bundles differ.
            device: cpu or cuda device used for prediction.
            not_found_value: Priority for candidate words without stored vectors.
            unreachable_penalty: Multiplier of predicted unreachability probability,
                added to the nonnegative distance estimate. Zero disables this term.
            is_admissible: Whether the caller guarantees the resulting costs never
                overestimate true remaining regular distance. Default False is
                appropriate
                for this learned model; the constructor does not prove that property.
        """
        super().__init__(is_admissible=is_admissible)
        self.model_path = Path(model_path)
        self.device = t.device(device)
        self.not_found_value = not_found_value
        self.unreachable_penalty = unreachable_penalty
        self.model: CostApproximation | None = None

    @property
    def options_display(self) -> list[str]:
        """Return checkpoint and inference options used in search displays."""
        return [
            self.model_path.name,
            f"UnreachablePenalty: {self.unreachable_penalty}",
        ]

    def _load_model(self) -> CostApproximation:
        """Load and retain the configured model checkpoint on first use."""
        if self.model is not None:
            return self.model

        # Import lazily so ordinary search imports do not initialize the
        # deep-learning package or create a package import cycle.
        from search_agent.search.deep_learn.cost_model import (
            CostApproximation,
        )

        logger.info(
            "Loading learned-cost model from %s on %s.",
            self.model_path,
            self.device,
        )
        model = CostApproximation.load_model(self.model_path, self.device)
        model.eval()
        self.model = model
        return model

    def _build_lexical_field_mask(
        self,
        available_lexical_fields: Collection[SelectableLexicalKey],
    ) -> Float[np.ndarray, f"{NUM_SELECTABLE_LEXICAL_KEYS}"]:
        """Encode enabled dictionary sections in the model's fixed enum order.

        Args:
            available_lexical_fields: Sections selected by EdgeConstraints.

        Returns:
            Float32 vector with one at selected enum positions and zero elsewhere.
        """
        mask = np.zeros(NUM_SELECTABLE_LEXICAL_KEYS, dtype=np.float32)
        for lexical_field in available_lexical_fields:
            mask[self._lexical_field_to_index[lexical_field]] = 1.0
        return mask

    def _build_pos_mask(
        self,
        available_pos: Collection[WinkPosTag],
    ) -> Float[np.ndarray, f"{NUM_WINK_POS_TAGS}"]:
        """Encode allowed contextual token tags in the model's fixed enum order.

        Args:
            available_pos: Wink tags selected by EdgeConstraints, not entry-level POS.

        Returns:
            Float32 vector matching cost_model's pos_mask feature columns.
        """
        mask = np.zeros(NUM_WINK_POS_TAGS, dtype=np.float32)
        for pos in available_pos:
            mask[self._pos_to_index[pos]] = 1.0
        return mask

    async def _score_nodes(
        self,
        nodes: Collection[SearchNode],
        target: SearchNode,
        target_embedding: Float[np.ndarray, "dims"],
        lexical_field_mask: Float[
            np.ndarray,
            f"{NUM_SELECTABLE_LEXICAL_KEYS}",
        ],
        pos_mask: Float[np.ndarray, f"{NUM_WINK_POS_TAGS}"],
        edge_constraints: EdgeConstraints,
        session: AsyncSession,
        model: CostApproximation,
    ) -> NodeScores:
        """Run one node batch against prepared learned-model inputs.

        Args:
            nodes: Discovered path versions to score.
            target: Target node whose word receives an exact zero score.
            target_embedding: Prepared target vector.
            lexical_field_mask: Dense lexical-field feature mask.
            pos_mask: Dense target-POS feature mask.
            edge_constraints: Remaining scalar graph features.
            session: Database session used to fetch node embeddings.
            model: Loaded cost-approximation model in evaluation mode.

        Returns:
            Predicted remaining-cost score for every supplied node, including
            configured missing-value scores when an embedding is unavailable.
        """
        if not nodes:
            return {}

        words = {node.word for node in nodes}
        word_scores = {word: self.not_found_value for word in words}
        rows = await get_semantic_embeddings(session, words)

        if rows:
            # The feature builder defines the exact training/inference layout.
            from search_agent.search.deep_learn.cost_model import build_cost_features

            found_words, found_embeddings = zip(*rows)
            current_embeddings = np.asarray(
                found_embeddings,
                dtype=np.float32,
            )
            target_embeddings = np.broadcast_to(
                target_embedding,
                current_embeddings.shape,
            )
            features = build_cost_features(
                current_embedding=current_embeddings,
                target_embedding=target_embeddings,
                lemmatized=edge_constraints.lemmatized,
                lexical_field_mask=lexical_field_mask,
                pos_mask=pos_mask,
            ).to(self.device)

            with t.no_grad():
                prediction = model(features)
                scores = prediction.cost.clamp_min(0.0)
                if self.unreachable_penalty:
                    # Positive reachability logits mean reachable.
                    unreachable_probability = t.sigmoid(-prediction.reachable_logit)
                    scores += self.unreachable_penalty * unreachable_probability

            word_scores.update(
                {
                    word: float(score)
                    for word, score in zip(
                        found_words,
                        scores.detach().cpu(),
                    )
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
        """Prepare the model, target vector, and game masks for repeated scoring.

        Args:
            target: SearchNode naming the fixed destination or opposite collide root.
            session: Open database session reused to load candidate word vectors.
            edge_constraints: Base-form mode, dictionary sections, and contextual POS
                encoded in every feature row supplied to this serving model.

        Returns:
            Async scorer producing nonnegative learned distances plus any configured
            unreachability penalty, with an exact zero for the target word.
        """
        # Reuse one serving network and encode rule masks once per fixed-target search.
        model = self._load_model()
        lexical_field_mask = self._build_lexical_field_mask(
            edge_constraints.available_lexical_fields
        )
        pos_mask = self._build_pos_mask(edge_constraints.available_pos)
        target_embedding = np.asarray(
            await get_semantic_embedding(session, target.word),
            dtype=np.float32,
        )

        async def score_nodes(
            nodes: Collection[SearchNode],
        ) -> NodeScores:
            """Predict node costs using the prepared target and game rules.

            Args:
                nodes: Discovered path versions to score; the same word can have
                    different
                    paths, but its remaining-distance estimate is shared within the
                    batch.

            Returns:
                One remaining-cost score per node, or the configured fallback for
                missing vectors.
            """
            return await self._score_nodes(
                nodes,
                target,
                target_embedding,
                lexical_field_mask,
                pos_mask,
                edge_constraints,
                session,
                model,
            )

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
