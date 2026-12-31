"""Expose the semantic-vector schema and connection registration helper."""

from .embedding_schema import (
    EMBEDDING_DIMENSION,
    EMBEDDINGS_INDEX_NAME,
    Embeddings,
    driver_setup,
)
from .schema import SEARCH_SCHEMA_NAME, SearchBase

__all__ = [
    "EMBEDDINGS_INDEX_NAME",
    "EMBEDDING_DIMENSION",
    "SEARCH_SCHEMA_NAME",
    "Embeddings",
    "SearchBase",
    "driver_setup",
]
