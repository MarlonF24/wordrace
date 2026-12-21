"""Define language-vector providers and retrieve aligned PostgreSQL embeddings."""

from __future__ import annotations

from collections.abc import Collection
from typing import Protocol

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import EMBEDDING_DIMENSION, Embeddings
from search_agent.search.contracts import LookupWord


async def get_semantic_embeddings(
    session: AsyncSession, words: Collection[LookupWord]
) -> list[tuple[str, np.ndarray]]:
    """Fetch known words and their vectors. Missing words are omitted from the result.

    Returned rows follow the database's order. Callers must align them by word,
    rather than assume that they follow the order of the requested words. Inputs
    must already follow LookupWord, as established by the public search methods
    or the exported dictionary. This lookup runs repeatedly during traversal,
    so it relies on that boundary instead of revalidating each batch.
    """
    result = await session.execute(
        select(Embeddings.word, Embeddings.embedding).where(Embeddings.word.in_(words))
    )
    return [
        (word, np.asarray(vector, dtype=np.float32)) for word, vector in result.tuples()
    ]


class WordEmbeddingLookup(Protocol):
    """Supply aligned word vectors from an injected source.

    Attributes:
        width: Values per word vector. Zero represents disabled language inputs.
    """

    width: int

    async def fetch(
        self, words: Collection[LookupWord], session: AsyncSession
    ) -> np.ndarray:
        """Return finite float32 rows in request order, with zeros for missing words."""
        ...


class DatabaseEmbeddingLookup:
    """Read aligned word vectors, with zero-width results when language is disabled.

    Attributes:
        width: Number of values per word. Zero skips database queries entirely.
    """

    def __init__(self, enabled: bool) -> None:
        """Select stored vectors or zero-width rows from the model's requirements."""
        self.width = EMBEDDING_DIMENSION if enabled else 0

    async def fetch(
        self, words: Collection[LookupWord], session: AsyncSession
    ) -> np.ndarray:
        """Align finite float32 vectors for normalized LookupWord keys in request order.

        Missing words receive zero vectors. See get_semantic_embeddings for the
        normalization precondition shared by both embedding lookup interfaces.
        """
        values = np.zeros((len(words), self.width), dtype=np.float32)
        if self.width and words:
            # Database order is independent of request order, so align by word identity.
            found = dict(await get_semantic_embeddings(session, words))
            for index, word in enumerate(words):
                if word in found:
                    values[index] = found[word]
        return np.nan_to_num(values, nan=0, posinf=0, neginf=0)
