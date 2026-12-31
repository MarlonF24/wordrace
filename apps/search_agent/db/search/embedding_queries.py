"""Look up word vectors in PostgreSQL and calculate an average for comparison.

Each vector is a list of numbers that represents a word's meaning. Callers
can subtract the same average from each vector before comparing two words.
For example, short dictionary terms can have similar vectors because the
model usually reads whole sentences. Subtracting the average removes what
the sampled terms have in common.
"""

from collections.abc import Collection

import numpy as np
import numpy.typing as npt
from jaxtyping import Float
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.search.contracts import LookupWord

from .embedding_schema import Embeddings


async def get_semantic_embeddings(
    session: AsyncSession, words: Collection[LookupWord]
) -> list[tuple[str, npt.NDArray[np.float32]]]:
    """Find the stored vectors for a group of words.

    Args:
        session: Open search database session. The caller manages its lifetime.
        words: Lowercase dictionary keys. Search validates the spelling once
            before asking for batches of vectors.

    Returns:
        One pair per matching word, with the vector as a float32 array.
        Missing words are omitted. Match by word because PostgreSQL may
        return the rows in a different order from the request.
    """
    # Fetch available vectors without assuming database row order matches the request.
    result = await session.execute(
        select(Embeddings.word, Embeddings.embedding).where(Embeddings.word.in_(words))
    )

    # Convert driver vectors to the float32 representation used by the feature builders.
    return [
        (word, np.asarray(vector, dtype=np.float32)) for word, vector in result.tuples()
    ]


_GLOBAL_MEAN_CACHE: dict[int, Float[np.ndarray, " dims"]] = {}


async def get_global_embedding_mean(
    session: AsyncSession,
    sample_limit: int = 1000,
) -> Float[np.ndarray, " dims"]:
    """Estimate a typical word vector by averaging a sample from the dictionary.

    Args:
        session: Open database session. This process assumes every session
            reads the same set of word vectors.
        sample_limit: Positive maximum number of rows to average. PostgreSQL
            can choose any rows because the query specifies no order.

    Returns:
        One mean per vector component. Later calls with the same limit share
        this array, even if the table changes. Leave the returned array unchanged.

    Raises:
        ValueError: The requested sample is empty or the table has no word vectors.
    """
    if sample_limit < 1:
        raise ValueError("Choose a sample of at least one word vector.")

    # The cache key is the requested limit, even if fewer rows were available.
    if sample_limit not in _GLOBAL_MEAN_CACHE:
        result = await session.execute(select(Embeddings.embedding).limit(sample_limit))
        vectors = result.scalars().all()
        if not vectors:
            raise ValueError(
                "The search.embeddings table has no word vectors. Load them before calculating an average."
            )

        # NumPy would return a single NaN for an empty table. Cache only a complete vector.
        _GLOBAL_MEAN_CACHE[sample_limit] = np.mean(
            np.asarray(vectors, dtype=np.float32),
            axis=0,
        )
    return _GLOBAL_MEAN_CACHE[sample_limit]
