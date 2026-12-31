"""Create shared database engines and session factories for the search service.

Asynchronous sessions serve HTTP/database search. Synchronous sessions support
example generation and bulk embedding reads. Connection callbacks register the
pgvector conversions needed to exchange numeric vectors with PostgreSQL.
"""

from __future__ import annotations

from pgvector.psycopg2 import register_vector as register_sync_vector
from psycopg2.extensions import connection as PsycopgConnection
from sqlalchemy import create_engine, event
from sqlalchemy.engine import AdaptedConnection
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry

from search_agent.environment import ENV

from .search import driver_setup as search_driver_setup

ASYNC_ENGINE = create_async_engine(ENV.database_url(), echo=False, pool_pre_ping=True)
"""Shared asynchronous PostgreSQL engine used by request-scoped sessions."""
SYNC_ENGINE = create_engine(
    ENV.database_url(driver="psycopg2"), echo=False, pool_pre_ping=True
)
"""Shared synchronous PostgreSQL engine used by offline processing."""


@event.listens_for(ASYNC_ENGINE.sync_engine, "connect")
def async_driver_setup(
    dbapi_connection: AdaptedConnection, connection_record: ConnectionPoolEntry
) -> None:
    """Register vector decoding whenever the asynchronous engine opens a connection.

    Args:
        dbapi_connection: SQLAlchemy's adapted asyncpg connection passed to the
            search_driver_setup to register pgvector.
        connection_record: Pool bookkeeping supplied by SQLAlchemy; unused here.
    """
    del connection_record
    search_driver_setup(dbapi_connection)


@event.listens_for(SYNC_ENGINE, "connect")
def sync_driver_setup(
    dbapi_connection: PsycopgConnection, connection_record: ConnectionPoolEntry
) -> None:
    """Register vector decoding for each new psycopg2 connection.

    Args:
        dbapi_connection: Newly opened synchronous DBAPI connection.
        connection_record: SQLAlchemy pool bookkeeping; unused here.
    """
    del connection_record
    register_sync_vector(dbapi_connection)


ASYNC_SESSION_MAKER = async_sessionmaker(bind=ASYNC_ENGINE)
"""Factory for asynchronous sessions; callers manage each session's lifetime."""
SYNC_SESSION_MAKER = sessionmaker(bind=SYNC_ENGINE)
"""Factory for synchronous sessions used by offline processing."""
