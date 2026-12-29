"""Look up word vectors in PostgreSQL and calculate an average for comparison.

Each vector is a list of numbers that represents a word's meaning. Callers
can subtract the same average from each vector before comparing words. This is useful for embeddings from a sentence transformer. The consistently short terms that the game uses will might be put in a condensed region of the embedding space, so subtracting the average can help distinguish them.
"""

from collections.abc import Collection

import numpy as np
import numpy.typing as npt
from jaxtyping import Float
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.search.contracts import LookupWord

from .schema import Embeddings


async def get_semantic_embeddings(
    session: AsyncSession, words: Collection[LookupWord]
) -> list[tuple[str, npt.NDArray[np.float32]]]:
    """Fetch known words and their vectors. Missing words are omitted from the result.

    Returned rows follow the database's order. Callers must align them by word,
    rather than assume that they follow the order of the requested words. Inputs
    must already follow LookupWord, as established by the public search methods
    or the exported dictionary. This lookup runs repeatedly during traversal,
    so it relies on that boundary instead of revalidating each batch.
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
    """Average each position in up to sample_limit stored word vectors.

    The first call for a limit reads rows without requesting any particular
    order. Later calls with the same limit reuse the result for the life of
    this process, even if the caller changes sessions or the table changes.
    """

    # The cache key is the requested limit, even if fewer rows were available.
    if sample_limit not in _GLOBAL_MEAN_CACHE:
        result = await session.execute(select(Embeddings.embedding).limit(sample_limit))
        _GLOBAL_MEAN_CACHE[sample_limit] = np.mean(
            np.asarray(result.scalars().all(), dtype=np.float32),
            axis=0,
        )
    return _GLOBAL_MEAN_CACHE[sample_limit]
