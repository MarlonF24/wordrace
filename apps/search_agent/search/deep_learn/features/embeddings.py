"""Read stored language vectors for semantic scoring and learned prediction."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from jaxtyping import Float
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import Embeddings


async def get_semantic_embedding(
    session: AsyncSession, word: str
) -> Float[np.ndarray, " dims"]:
    """Fetch one word's language vector, raising when that word has no stored vector."""
    result = await session.execute(
        select(Embeddings.embedding).where(Embeddings.word == word)
    )
    return result.scalar_one()


async def get_semantic_embeddings(
    session: AsyncSession, words: Collection[str]
) -> list[tuple[str, np.ndarray]]:
    """Fetch known words and their vectors. Missing words are omitted from the result.

    Returned rows follow the database's order. Callers must align them by word,
    rather than assume that they follow the order of the requested words.
    """
    result = await session.execute(
        select(Embeddings.word, Embeddings.embedding).where(Embeddings.word.in_(words))
    )
    return [
        (word, np.asarray(vector, dtype=np.float32)) for word, vector in result.tuples()
    ]
