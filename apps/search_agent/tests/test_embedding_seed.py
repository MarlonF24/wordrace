"""Check embedding-load boundaries without model downloads or database writes."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from psycopg2.extensions import connection as PsycopgConnection
from sqlalchemy import Table

pytest.importorskip("sentence_transformers")

from search_agent.db import EMBEDDING_DIMENSION, EMBEDDINGS_INDEX_NAME, Embeddings
from search_agent.db.search import embedding_queries
from search_agent.db.search import seed_embeddings as seeding


def test_empty_embedding_table_does_not_cache_an_invalid_mean() -> None:
    """A later load must be visible after a request finds an empty table."""
    session = MagicMock()
    result = MagicMock()
    session.execute = AsyncMock(return_value=result)
    result.scalars.return_value.all.side_effect = [[], [[2.0, 4.0], [4.0, 8.0]]]

    # Reuse the same limit for both requests so a bad cached value would mask the new data.
    with patch.object(embedding_queries, "_GLOBAL_MEAN_CACHE", new_callable=dict):
        with pytest.raises(ValueError, match="no word vectors"):
            asyncio.run(embedding_queries.get_global_embedding_mean(session))
        mean = asyncio.run(embedding_queries.get_global_embedding_mean(session))
        np.testing.assert_array_equal(mean, [3.0, 6.0])


@pytest.mark.parametrize("populated", [False, True])
def test_seed_preserves_existing_data_and_records_generation(
    tmp_path: Path, populated: bool
) -> None:
    """Reject mixed generations and keep copied word/vector rows tied to exact provenance."""
    # Inject model outputs and database services to exercise only the seeder's orchestration.
    model = MagicMock()
    model.get_embedding_dimension.return_value = EMBEDDING_DIMENSION
    model.encode.return_value = np.ones((2, EMBEDDING_DIMENSION), dtype=np.float32)
    connection = MagicMock()
    connection.scalar.return_value = "existing" if populated else None
    connection.scalars.side_effect = [["dog", 'rock"n'], []]
    driver = MagicMock(spec=PsycopgConnection)
    connection.connection.driver_connection = driver
    cursor = driver.cursor.return_value.__enter__.return_value
    table = Embeddings.__table__
    assert isinstance(table, Table)
    index = next(item for item in table.indexes if item.name == EMBEDDINGS_INDEX_NAME)
    settings = seeding.EmbeddingSeedSettings(
        device="cpu", report=tmp_path / "generation.json"
    )

    with (
        patch.object(seeding, "SentenceTransformer", return_value=model),
        patch.object(seeding.HfApi, "model_info", return_value=MagicMock(sha="a" * 40)),
        patch.object(seeding.SYNC_ENGINE, "begin") as begin,
        patch.object(index, "drop") as drop,
        patch.object(index, "create") as create,
    ):
        begin.return_value.__enter__.return_value = connection
        if populated:
            # A populated destination must remain untouched, including its vector index.
            with pytest.raises(ValueError, match="empty"):
                seeding.seed_embeddings(settings)
            drop.assert_not_called()
            cursor.copy_expert.assert_not_called()
            assert not settings.report.exists()
            return

        # PostgreSQL rows and exported provenance must describe the same completed generation.
        seeding.seed_embeddings(settings)
        copied = list(
            csv.reader(cursor.copy_expert.call_args.args[1].getvalue().splitlines())
        )
        assert [row[0] for row in copied] == ["dog", 'rock"n']
        metadata = json.loads(settings.report.read_text())
        assert metadata["rows"] == 2 and metadata["resolved_revision"] == "a" * 40
        assert metadata["normalized"] and metadata["finished_at"]
        create.assert_called_once_with(connection)
