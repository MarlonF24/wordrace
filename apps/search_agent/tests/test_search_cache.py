"""Check cache identity and opt-in PostgreSQL persistence without reading player data."""

import asyncio
import os
from unittest.mock import patch
from uuid import uuid4

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert

from search_agent.db import GameMode
from search_agent.db.connections import ASYNC_ENGINE
from search_agent.db.search.result_cache import (
    cache_key,
    close_cache,
    read_result,
    write_result,
)
from search_agent.db.search.schema import ExactSearchResult
from search_agent.search.contracts import EdgeConstraints, RegularSearchResult


def test_cache_identity_includes_graph_objective_and_all_link_rules() -> None:
    """A proof cannot cross dictionary releases, objectives or displayed-word rules."""
    rules = EdgeConstraints()
    original = cache_key("dog", "cat", rules, GameMode.REGULAR, "snapshot")
    assert original != cache_key("cat", "dog", rules, GameMode.REGULAR, "snapshot")
    assert original != cache_key("dog", "cat", rules, GameMode.COLLIDE, "snapshot")
    assert original != cache_key("dog", "cat", rules, GameMode.REGULAR, "next-snapshot")
    assert original != cache_key(
        "dog", "cat", EdgeConstraints(lemmatized=False), GameMode.REGULAR, "snapshot"
    )
    assert original != cache_key(
        "dog",
        "cat",
        EdgeConstraints(available_pos=frozenset()),
        GameMode.REGULAR,
        "snapshot",
    )
    assert original != cache_key(
        "dog",
        "cat",
        EdgeConstraints(available_lexical_fields=frozenset()),
        GameMode.REGULAR,
        "snapshot",
    )


def test_connection_failure_leaves_search_available() -> None:
    """A refused PostgreSQL connection must not turn a usable search into HTTP 500."""
    result = RegularSearchResult(
        start_path=("dog", "cat"), status="exact", graph_id="test"
    )

    def failures(operation: str) -> float:
        """Check that the dashboard distinguishes failed reads from failed writes."""
        value = REGISTRY.get_sample_value(
            "wordrace_cache_failures_total", {"operation": operation}
        )
        assert value is not None
        return value

    reads, writes = failures("read"), failures("write")

    # The driver can raise a connection error before SQLAlchemy has a session.
    with patch("search_agent.db.search.result_cache._sessions") as sessions:
        sessions.side_effect = ConnectionRefusedError()
        sessions.begin.side_effect = ConnectionRefusedError()
        assert (
            asyncio.run(read_result("missing", result_type=RegularSearchResult)) is None
        )
        asyncio.run(write_result("missing", result))
        assert failures("read") == reads + 1
        assert failures("write") == writes + 1


@pytest.mark.skipif(
    os.getenv("WORDRACE_DATABASE_TESTS") != "1",
    reason="requires migrated local PostgreSQL",
)
def test_postgres_cache_commits_only_proofs() -> None:
    """A limited answer must not prevent a later exact result from being persisted."""

    async def exercise() -> None:
        """Create one uniquely identified cache row and remove only that row in finally."""
        graph = f"test-{uuid4()}"
        key = cache_key("dog", "cat", EdgeConstraints(), GameMode.REGULAR, graph)
        try:
            limited = RegularSearchResult(
                start_path=("dog", "pet", "cat"), status="route_found", graph_id=graph
            )
            await write_result(key, limited)
            assert await read_result(key, result_type=RegularSearchResult) is None
            proof = RegularSearchResult(
                start_path=("dog", "cat"),
                status="exact",
                stop_reason="proved",
                graph_id=graph,
            )
            # Insert an invalid proof directly, bypassing the cache's writer.
            # Search should treat it as a miss and replace it with a valid proof.
            async with ASYNC_ENGINE.begin() as connection:
                await connection.execute(
                    insert(ExactSearchResult).values(
                        key=key,
                        result={
                            "status": "exact",
                            "start_path": [],
                            "graph_id": graph,
                        },
                    )
                )
            assert await read_result(key, result_type=RegularSearchResult) is None
            await write_result(key, proof)
            assert await read_result(key, result_type=RegularSearchResult) == proof
        finally:
            # Never truncate shared cache data or touch embeddings and player histories.
            async with ASYNC_ENGINE.begin() as connection:
                await connection.execute(
                    delete(ExactSearchResult).where(ExactSearchResult.key == key)
                )
            # Neither pool may keep connections attached to this test's event loop.
            await ASYNC_ENGINE.dispose()
            await close_cache()

    asyncio.run(exercise())
