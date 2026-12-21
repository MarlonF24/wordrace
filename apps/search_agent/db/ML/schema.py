"""Map stored word vectors and database graph metadata in the ml schema.

An embedding is a fixed-width numeric representation of word meaning, not a
trained route model. The active graph exporter writes a separate Parquet vertex
index; database graph_id values must not be assumed to match that index.
"""

from __future__ import annotations
from sqlalchemy import (
    SMALLINT,
    TEXT,
    Integer,
    event,
    Connection,
    text,
    CheckConstraint,
    ForeignKeyConstraint,
    Index,
)
from sqlalchemy.orm import DeclarativeBase, mapped_column, Mapped
from sqlalchemy.ext.asyncio import AsyncAttrs
from pgvector.sqlalchemy import Vector
from pgvector.asyncpg import register_vector

from search_agent.db.dictionary import Words
import numpy as np

ML_SCHEMA_NAME = "ml"


class MLBase(DeclarativeBase, AsyncAttrs):
    """SQLAlchemy metadata base for ml tables, with asynchronous attribute support."""

    __table_args__ = {"schema": ML_SCHEMA_NAME}


EMBEDDINGS_INDEX_NAME = "idx_embeddings_embedding"

EMBEDDING_DIMENSION = 384


class Embeddings(MLBase):
    """Associate one single-token vocabulary key with its semantic vector.

    Attributes:
        word: Primary key referencing dictionary.Words.word. A database check rejects
            whitespace, so this table does not currently store multiword terms.
        graph_id: Optional vertex identifier used by database graph producers. The
            active graph.export_ids builds its own sorted-word mapping for Parquets.
        embedding: Vector with EMBEDDING_DIMENSION values. The HNSW database index
            supports approximate cosine-neighbor queries; the vector itself is also
            read directly for model features and exact archive matching.
    """

    __tablename__ = "embeddings"
    __table_args__ = (
        ForeignKeyConstraint(["word"], [Words.word], name="embeddings_word_fkey"),
        CheckConstraint(
            "word !~ '\\s'", name="no_space_in_term"
        ),  # only single token words
        Index(
            EMBEDDINGS_INDEX_NAME,
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("idx_graph_id", "graph_id"),
        {"schema": ML_SCHEMA_NAME},
    )

    word: Mapped[str] = mapped_column(TEXT, primary_key=True)
    graph_id: Mapped[int] = mapped_column(
        Integer, nullable=True
    )  # store id translation for graph algorithms
    embedding: Mapped[np.ndarray] = mapped_column(Vector(EMBEDDING_DIMENSION))


class Graph(MLBase):
    """Map one directed relation in the database's ml.graph table.

    Attributes:
        source_id: Vertex identifier from this table's producer-side mapping.
        target_id: Vertex reached by following the relation.
        lexical_field: Small integer identifying the dictionary section of the link.
        lemmatized: Whether the destination uses a clicked word's base form.

    The four fields form the primary key. IgraphSearch reads the separate exported
    node/edge Parquets rather than querying this table during route search.
    """

    __tablename__ = "graph"
    __table_args__ = {"schema": ML_SCHEMA_NAME}

    source_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    target_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    lexical_field: Mapped[str] = mapped_column(SMALLINT, primary_key=True)
    lemmatized: Mapped[bool] = mapped_column(nullable=False, primary_key=True)


@event.listens_for(MLBase.metadata, "before_create")
def create_vector_extension(target, connection: Connection, **kw):
    """Ensure the ml schema and vector extension exist before SQLAlchemy creates tables.

    Args:
        target: SQLAlchemy metadata object that emitted before_create; unused here.
        connection: Connection on which schema/extension DDL is executed.
        kw: Additional event arguments supplied by SQLAlchemy; unused here.

    Database extension-creation privileges are required if vector is not installed.
    """
    connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {ML_SCHEMA_NAME};"))
    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))


def driver_setup(connection):
    """Register vector conversion on a SQLAlchemy-adapted asyncpg connection.

    Args:
        connection: Adapted DBAPI connection exposing run_async, which invokes
            pgvector's register_vector against its underlying asyncpg connection.
    """
    connection.run_async(register_vector)
