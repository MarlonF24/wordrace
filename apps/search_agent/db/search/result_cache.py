"""Reuse proved search results across HTTP requests and service restarts.

The search service owns these rows; they contain no player or game identifiers.
Only immutable graph snapshots are eligible. Database failures leave search usable.
"""

from __future__ import annotations

import hashlib
import json

from prometheus_client import Counter
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from search_agent.db import GameMode
from search_agent.db.search.schema import ExactSearchResult
from search_agent.environment import ENV
from search_agent.logger import logger
from search_agent.search.contracts import (
    EdgeConstraints,
    RegularSearchResult,
)

CACHE_FORMAT_VERSION = 1
"""Increase when rule interpretation changes without changing the graph artifact identity."""


CACHE_FAILURES = Counter(
    "wordrace_cache_failures",
    "Cache exceptions that prevented a read or write while search remained available.",
    ["operation"],
)
# Show zero errors on the dashboard before the first failed lookup.
CACHE_READ_FAILURES = CACHE_FAILURES.labels("read")
CACHE_WRITE_FAILURES = CACHE_FAILURES.labels("write")

# Cache lookups read ordinary JSON. They do not need the database connection
# setup that converts word vectors for the learned model.
_engine = create_async_engine(ENV.database_url(), pool_pre_ping=True)
_sessions = async_sessionmaker(_engine)


def cache_key(
    start: str,
    target: str,
    constraints: EdgeConstraints,
    mode: GameMode,
    graph_id: str,
) -> str:
    """Build the lookup key for a pair of words under one set of rules.

    Args:
        start: Lowercase word on the first side.
        target: Fixed destination or the current word on the other side in Collide.
        constraints: All legal-link rules, including displayed words versus lemmas.
        mode: Search objective; Regular and Collide never share results.
        graph_id: Loaded immutable graph identity, not a caller's declaration.

    Returns:
        The same key for hints and verification, even when the caller
        lists the sections or parts of speech in a different order.
    """
    # A shortest route stays shortest even if the next request has less
    # time to search. Keep the order of the words, but sort each set of rules.
    definition = {
        "format": CACHE_FORMAT_VERSION,
        "graph": graph_id,
        "mode": mode.value,
        "start": start,
        "target": target,
        "lemmatized": constraints.lemmatized,
        "fields": sorted(constraints.available_lexical_fields),
        "pos": sorted(constraints.available_pos),
    }
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


async def read_result[Result: RegularSearchResult](
    key: str, *, result_type: type[Result]
) -> Result | None:
    """Read a saved minimum or a saved finding that no route exists.

    Args:
        key: Key returned by cache_key for this request.
        result_type: RegularSearchResult or CollideSearchResult, matching the key's mode.

    Returns:
        The same concrete result type, or None on a miss, invalid row or storage failure.
    """
    # A refused connection can raise OSError before SQLAlchemy runs the query.
    try:
        async with _sessions() as session:
            value = await session.scalar(
                select(ExactSearchResult.result).where(ExactSearchResult.key == key)
            )
        if value is None:
            return None

        # Validate stored JSON too. Older rows may no longer obey the result rules.
        result = result_type.model_validate(value)
        return result if result.status in {"exact", "unreachable"} else None
    except SQLAlchemyError, OSError, ValidationError:
        CACHE_READ_FAILURES.inc()
        logger.warning(
            "Search cache read failed; computing the request normally.", exc_info=True
        )
        return None


async def write_result(key: str, result: RegularSearchResult) -> None:
    """Save a confirmed result before returning it to the caller.

    Args:
        key: Key returned by cache_key for this request.
        result: Solver response; incomplete and non-optimal responses are ignored.

    Returns:
        None. Database failures are logged and do not discard the computed response.
    """
    # A longer search might improve an estimate or find a route after a timeout.
    if result.status not in {"exact", "unreachable"}:
        return
    try:
        async with _sessions.begin() as session:
            # Replace a damaged row on the next successful search. Concurrent
            # searches for the same pair can finish in either order.
            payload = result.model_dump(mode="json")
            await session.execute(
                insert(ExactSearchResult)
                .values(key=key, result=payload)
                .on_conflict_do_update(
                    index_elements=[ExactSearchResult.key], set_={"result": payload}
                )
            )
    except SQLAlchemyError, OSError:
        CACHE_WRITE_FAILURES.inc()
        logger.warning(
            "Search cache write failed; returning the computed response.", exc_info=True
        )


async def close_cache() -> None:
    """Release cache connections when the HTTP service shuts down."""
    await _engine.dispose()
