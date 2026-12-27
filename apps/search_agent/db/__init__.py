"""Expose database schema types without constructing connection pools.

Database engines and session factories are owned by search_agent.db.db. Import
that module at the service or batch-job boundary that needs database access.
"""

from search_agent.db.generated.dictionary import (
    Dictionary,
    DictionaryRaw,
    DummyTable,
    SelectableLexicalKey,
    WiktionaryPosTag,
    WinkPosTag,
    Words,
)
from search_agent.db.ML.schema import (
    EMBEDDING_DIMENSION,
    EMBEDDINGS_INDEX_NAME,
    ML_SCHEMA_NAME,
    Embeddings,
    MLBase,
)

NUM_SELECTABLE_LEXICAL_KEYS = len(SelectableLexicalKey)
"""Number of selectable dictionary fields, in SelectableLexicalKey declaration order."""
NUM_WINK_POS_TAGS = len(WinkPosTag)
"""Number of token POS tags, in WinkPosTag declaration order."""

__all__ = [
    "EMBEDDINGS_INDEX_NAME",
    "EMBEDDING_DIMENSION",
    "ML_SCHEMA_NAME",
    "NUM_SELECTABLE_LEXICAL_KEYS",
    "NUM_WINK_POS_TAGS",
    "Dictionary",
    "DictionaryRaw",
    "DummyTable",
    "Embeddings",
    "MLBase",
    "SelectableLexicalKey",
    "WiktionaryPosTag",
    "WinkPosTag",
    "Words",
]
