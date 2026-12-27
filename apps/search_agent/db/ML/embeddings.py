"""Read semantic vectors and bounded centering statistics from the embedding store."""

from collections.abc import Collection

import numpy as np
import numpy.typing as npt
from jaxtyping import Float
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db.ML.schema import Embeddings
from search_agent.search.contracts import LookupWord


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
    """Return a cached mean over a bounded sample of stored embeddings.

    Args:
        session: Async SQLAlchemy session used on the first request for a
            given sample size.
        sample_limit: Maximum number of embedding rows included in the mean.

    Returns:
        The mean embedding vector of ``sample_limit`` many sampled embeddings.
        The mean for a specific sample size is cached in _GLOBAL_MEAN_CACHE for the lifetime of the process.
    """

    # Reuse the same centering vector across target bindings with this sample size.
    if sample_limit not in _GLOBAL_MEAN_CACHE:
        result = await session.execute(select(Embeddings.embedding).limit(sample_limit))
        _GLOBAL_MEAN_CACHE[sample_limit] = np.mean(
            np.asarray(result.scalars().all(), dtype=np.float32),
            axis=0,
        )
    return _GLOBAL_MEAN_CACHE[sample_limit]
