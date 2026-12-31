"""Expose database schema types without constructing connection pools.

Database engines and session factories are owned by search_agent.db.connections. Import
that module at the service or batch-job boundary that needs database access.
"""

from .generated.dictionary import (
    Dictionary,
    DictionaryRaw,
    DummyTable,
    SelectableLexicalKey,
    WiktionaryPosTag,
    WinkPosTag,
    Words,
)
from .generated.public import GameMode
from .search.embedding_schema import (
    EMBEDDING_DIMENSION,
    EMBEDDINGS_INDEX_NAME,
    Embeddings,
)
from .search.schema import SEARCH_SCHEMA_NAME, SearchBase

NUM_SELECTABLE_LEXICAL_KEYS = len(SelectableLexicalKey)
"""Number of selectable dictionary fields, in SelectableLexicalKey declaration order."""
NUM_WINK_POS_TAGS = len(WinkPosTag)
"""Number of token POS tags, in WinkPosTag declaration order."""

__all__ = [
    "EMBEDDINGS_INDEX_NAME",
    "EMBEDDING_DIMENSION",
    "NUM_SELECTABLE_LEXICAL_KEYS",
    "NUM_WINK_POS_TAGS",
    "SEARCH_SCHEMA_NAME",
    "Dictionary",
    "DictionaryRaw",
    "DummyTable",
    "Embeddings",
    "GameMode",
    "SearchBase",
    "SelectableLexicalKey",
    "WiktionaryPosTag",
    "WinkPosTag",
    "Words",
]
