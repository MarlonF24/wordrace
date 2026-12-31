"""Use similarity in meaning to decide which words search should try first.

Each word has a stored vector of numbers. Cosine similarity compares the
directions of two vectors. A high similarity can make a word worth trying,
but it cannot tell us how many dictionary links lead from it to the target.
"""

import math
from collections.abc import Collection

import numpy as np
from search_agent.db.search.embedding_queries import (
    get_global_embedding_mean,
    get_semantic_embeddings,
)
from search_agent.search.contracts import LinkLookupConstraints, LookupWord
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine_similarity
from sqlalchemy.ext.asyncio import AsyncSession

from .heuristic import BoundHeuristic, CallableHeuristic, Heuristic, WordScores


class WordEmbeddingSimilarityHeuristic(Heuristic):
    """Prefer words with vectors pointing in a similar direction to the target.

    Search tries lower scores first, so we negate the similarity. These
    scores can order words but cannot rule out a shorter route.
    """

    def __init__(
        self,
        session: AsyncSession,
        use_global_mean: bool = False,
        not_found_value: float = math.inf,
    ) -> None:
        """Choose how to compare word vectors for this search.

        Args:
            session: Database session the caller keeps open through scoring.
            use_global_mean: Subtract the same sample average from each vector
                before comparing them. By default compare the vectors as stored.
            not_found_value: Score when either vector is missing. By default
                try those words last. The target itself always scores zero.

        Raises:
            ValueError: The missing-word score is NaN, which cannot order words.
        """
        if math.isnan(not_found_value):
            raise ValueError("Missing-embedding priority cannot be NaN.")
        self.session = session
        self.use_global_mean = use_global_mean
        self.not_found_value = not_found_value

    async def bind_target(
        self, target: LookupWord, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Look up the target once for all groups of words in this search.

        Args:
            target: Lowercase dictionary word to compare against.
            constraints: Rules for following links. These affect which words
                search can reach, but do not change their stored vectors.

        Returns:
            A function that scores a group of words using this target and session.
        """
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
            """Compare each available word with the same target.

            Args:
                words: Dictionary keys waiting to be ranked.

            Returns:
                A score for every distinct word, including words with no vector.
            """
            # Keep the missing score for words that the database omits.
            scores = dict.fromkeys(words, self.not_found_value)
            if target_vector is not None and words:
                found = await get_semantic_embeddings(self.session, words)
                if found:
                    # Keep names beside the returned vectors because database order can vary.
                    names, vectors = zip(*found, strict=True)
                    values = np.asarray(vectors, dtype=np.float32)
                    if mean is not None:
                        values = values - mean

                    # Higher similarity should move a word toward the front of the queue.
                    similarities = map(
                        float,
                        pairwise_cosine_similarity(
                            values, target_vector.reshape(1, -1)
                        ).ravel(),
                    )
                    for name, similarity in zip(names, similarities, strict=True):
                        scores[name] = -similarity

            # Reaching the target costs no further moves, even if it has no vector.
            if target in scores:
                scores[target] = 0.0
            return scores

        return CallableHeuristic(score_words)
