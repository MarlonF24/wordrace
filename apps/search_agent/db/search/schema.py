"""Describe the search tables for SQLAlchemy and Alembic.

The result cache and the word vectors in embedding_schema share SearchBase.
The migration command can inspect their columns without creating a pool for
API requests.
"""

from datetime import datetime

from sqlalchemy import DateTime, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SEARCH_SCHEMA_NAME = "search"
"""PostgreSQL schema for word vectors and confirmed search results."""


class SearchBase(DeclarativeBase, AsyncAttrs):
    """Collect the table definitions Alembic manages for the search service."""


class ExactSearchResult(SearchBase):
    """A shortest route or a finding that no route exists for these words and rules."""

    __tablename__ = "exact_results"
    __table_args__ = ({"schema": SEARCH_SCHEMA_NAME},)
    key: Mapped[str] = mapped_column(Text, primary_key=True)
    """Key for these words, game mode, rules, graph and cache format."""
    result: Mapped[dict[str, object]] = mapped_column(JSONB)
    """The internal route endpoints need the full paths, even when a hint requested only a count."""
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    """Time of the first write. Replacing a damaged result keeps this timestamp."""
