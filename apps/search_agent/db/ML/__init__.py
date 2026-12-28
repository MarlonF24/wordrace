"""Expose the semantic-vector schema and connection registration helper."""

from .schema import (
    EMBEDDING_DIMENSION,
    EMBEDDINGS_INDEX_NAME,
    ML_SCHEMA_NAME,
    Embeddings,
    MLBase,
    driver_setup,
)

__all__ = [
    "EMBEDDINGS_INDEX_NAME",
    "EMBEDDING_DIMENSION",
    "ML_SCHEMA_NAME",
    "Embeddings",
    "MLBase",
    "driver_setup",
]
