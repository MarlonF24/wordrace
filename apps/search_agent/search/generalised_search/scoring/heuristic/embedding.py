"""Guide word search through stored semantic-vector cosine similarity.

This implementation supplies ordering signals rather than distance bounds.
Database resources belong to the enclosing request, and target inputs are cached
for its scoring batches.
"""

import math
from collections.abc import Collection

import numpy as np
from search_agent.db.ML.embeddings import (
    get_global_embedding_mean,
    get_semantic_embeddings,
)
from search_agent.search.contracts import LinkLookupConstraints, LookupWord
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine_similarity
from sqlalchemy.ext.asyncio import AsyncSession

from .heuristic import BoundHeuristic, CallableHeuristic, Heuristic, WordScores


class WordEmbeddingSimilarityHeuristic(Heuristic):
    """Use negative cosine similarity for ordering, without admissibility claims.

    session belongs to the enclosing request. Missing source or target vectors
    receive not_found_value; the target itself always receives zero.
    """

    def __init__(
        self,
        session: AsyncSession,
        use_global_mean: bool = False,
        not_found_value: float = math.inf,
    ) -> None:
        """Configure vector lookup, optional centering, and missing-vector priorities.

        The caller keeps session open throughout binding and scoring. Centering
        subtracts get_global_embedding_mean from both vectors before comparison.
        not_found_value may be infinite but must support ordered comparisons."""
        if math.isnan(not_found_value):
            raise ValueError("Missing-embedding priority cannot be NaN.")
        self.session, self.use_global_mean, self.not_found_value = (
            session,
            use_global_mean,
            not_found_value,
        )
        """session: Caller-managed session used to fetch source and target vectors.

        use_global_mean: Whether to subtract the dictionary-wide mean vector before comparing vectors.

        not_found_value: Ordering score assigned when an embedding is missing; infinity is allowed."""

    async def bind_target(
        self, target: LookupWord, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Read target inputs once and retain the injected session for source batches."""
        # Centering applies equally to both endpoints; a missing target stays unavailable.
        rows = await get_semantic_embeddings(self.session, [target])
        mean = (
            await get_global_embedding_mean(self.session)
            if self.use_global_mean and rows
            else None
        )
        target_vector = rows[0][1] if rows else None
        if target_vector is not None and mean is not None:
            target_vector = target_vector - mean

        async def score_words(words: Collection[LookupWord]) -> WordScores:
            """Align fetched vectors by word and preserve explicit missing-value priorities."""
            scores = dict.fromkeys(words, self.not_found_value)
            if target_vector is not None and words:
                found = await get_semantic_embeddings(self.session, words)
                if found:
                    names, vectors = zip(*found, strict=True)
                    values = np.asarray(vectors, dtype=np.float32)
                    if mean is not None:
                        values = values - mean
                    scores.update(
                        zip(
                            names,
                            map(
                                float,
                                -pairwise_cosine_similarity(
                                    values, target_vector.reshape(1, -1)
                                ).ravel(),
                            ),
                            strict=True,
                        )
                    )
            if target in scores:
                scores[target] = 0.0
            return scores

        return CallableHeuristic(score_words)
