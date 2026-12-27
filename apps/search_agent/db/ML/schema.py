"""Map semantic word vectors independently of graph vertex identities.

Embeddings may represent any dictionary vocabulary key, including multiword
terms. Exported graph IDs and relations are owned by the graph artifact format.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from pgvector.asyncpg import register_vector
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    TEXT,
    Connection,
    ForeignKeyConstraint,
    Index,
    MetaData,
    event,
    text,
)
from sqlalchemy.engine import AdaptedConnection
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from search_agent.db.generated.dictionary import Words

ML_SCHEMA_NAME = "ml"
EMBEDDINGS_INDEX_NAME = "idx_embeddings_embedding"
EMBEDDING_DIMENSION = 384


class MLBase(DeclarativeBase, AsyncAttrs):
    """Provide SQLAlchemy metadata for semantic-vector tables in the ml schema."""


class Embeddings(MLBase):
    """Associate one dictionary vocabulary key with its semantic vector.

    Attributes:
        word: Primary key referencing dictionary.words.word. Whitespace is allowed.
        embedding: Float32 vector with EMBEDDING_DIMENSION values. The HNSW index
            supports approximate cosine-neighbor queries; features also read the
            vector directly.
    """

    __tablename__ = "embeddings"
    __table_args__ = (
        ForeignKeyConstraint(["word"], [Words.word], name="embeddings_word_fkey"),
        Index(
            EMBEDDINGS_INDEX_NAME,
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        {"schema": ML_SCHEMA_NAME},
    )

    word: Mapped[str] = mapped_column(TEXT, primary_key=True)
    embedding: Mapped[npt.NDArray[np.float32]] = mapped_column(
        Vector(EMBEDDING_DIMENSION)
    )


@event.listens_for(MLBase.metadata, "before_create")
def create_vector_extension(
    target: MetaData, connection: Connection, **kwargs: object
) -> None:
    """Create the required schema and vector extension before table creation.

    The supplied connection requires extension-creation privileges when vector is
    absent. target and kwargs are SQLAlchemy event metadata and are unused.
    """
    del target, kwargs
    connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {ML_SCHEMA_NAME}"))
    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


def driver_setup(connection: AdaptedConnection) -> None:
    """Register pgvector conversion on SQLAlchemy's adapted asyncpg connection."""
    connection.run_async(register_vector)
