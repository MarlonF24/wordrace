"""Generate word vectors on CPU or GPU and COPY them into an empty embedding table.

Sentence Transformers owns tokenization, pooling, batching and normalization.
Only nonempty, single-token dictionary keys are eligible because ml.embeddings
currently rejects whitespace. The entire load, index rebuild and provenance
comment commit together. Database generation failures roll back the load. Existing vectors are never
overwritten or mixed with a different generation configuration.
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
from huggingface_hub import HfApi
from pgvector import Vector
from psycopg2 import sql
from psycopg2.extensions import connection as PsycopgConnection
from pydantic import BaseModel, NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sentence_transformers import SentenceTransformer
from sqlalchemy import Table, select

from search_agent.db import (
    EMBEDDING_DIMENSION,
    EMBEDDINGS_INDEX_NAME,
    SYNC_ENGINE,
    Embeddings,
    Words,
)


class EmbeddingSeedSettings(BaseSettings):
    """Select the source model, compute device and bounded working batches.

    Attributes:
        model_id: Hugging Face Sentence Transformers repository with 384-dimensional
            outputs. Its saved pipeline specifies pooling and any text prompts.
        revision: Branch, tag or commit to resolve to an exact commit before loading.
        device: PyTorch device, such as cuda, cuda:1 or cpu.
        batch_size: Maximum words encoded together on the selected device.
        chunk_size: Maximum words and output vectors held for one PostgreSQL COPY.
        max_sequence_length: Maximum tokenizer tokens per word, including special tokens.
        report: Local JSON file receiving the same provenance stored on the DB table.

    Database credentials come from the normal ENV settings and are excluded from
    provenance. Input text is the dictionary word itself, without its definition.
    """

    model_config = SettingsConfigDict(
        cli_kebab_case=True, env_prefix="EMBEDDING_SEED_", extra="forbid"
    )
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    revision: str = "main"
    device: str = "cuda"
    batch_size: PositiveInt = 512
    chunk_size: PositiveInt = 10000
    max_sequence_length: PositiveInt = 256
    report: Path = Path("embedding-generation.json")


class EmbeddingGeneration(BaseModel):
    """Record how one complete embedding table was generated.

    Attributes:
        settings: Model, tokenizer limit, device and batch configuration.
        resolved_revision: Exact Hub commit used for the weights and tokenizer.
        started_at: UTC time when generation began.
        finished_at: UTC completion time, assigned before committing the table.
        rows: Number of dictionary words written by this generation.
        input_text: Database column used as input, without definitions or context.
        normalized: Whether output vectors have unit length.
        precision: Floating-point format of model parameters and stored vectors.
        model_modules: Library description of the transformer and pooling modules.
        packages: Installed versions of the libraries used to generate vectors.
    """

    settings: EmbeddingSeedSettings
    resolved_revision: str
    started_at: datetime
    finished_at: datetime | None = None
    rows: NonNegativeInt = 0
    input_text: str = "dictionary.words.word"
    normalized: Literal[True] = True
    precision: Literal["float32"] = "float32"
    model_modules: str
    packages: dict[str, str]


def seed_embeddings(settings: EmbeddingSeedSettings) -> None:
    """Load one pinned model and atomically seed an empty ml.embeddings table.

    Requires dictionary vocabulary, the existing embedding schema and permission
    to lock the table and rebuild its vector index. Use an offline destination
    database. Other transactions may wait for this complete load to finish.
    The table comment records model configuration and package versions for dumps.
    A failed load can be restarted from the beginning with the same command.
    """
    # Resolve mutable Hub names before loading so provenance identifies the actual weights.
    revision = HfApi().model_info(settings.model_id, revision=settings.revision).sha
    if revision is None:
        raise ValueError("The model repository did not provide a resolved revision.")
    model = SentenceTransformer(
        settings.model_id, revision=revision, device=settings.device
    )
    model.float().eval()
    model.max_seq_length = settings.max_sequence_length
    if model.get_embedding_dimension() != EMBEDDING_DIMENSION:
        raise ValueError(
            f"The database requires {EMBEDDING_DIMENSION}-dimensional embeddings."
        )

    # Keep configuration and resolved model details together for reproducible future exports.
    provenance = EmbeddingGeneration(
        settings=settings,
        resolved_revision=revision,
        started_at=datetime.now(UTC),
        model_modules=str(model),
        packages={
            name: version(name)
            for name in ("sentence-transformers", "transformers", "torch", "numpy")
        },
    )
    table = Embeddings.__table__
    assert isinstance(table, Table) and table.schema is not None
    table_name = sql.Identifier(table.schema, table.name)
    vector_index = next(
        index for index in table.indexes if index.name == EMBEDDINGS_INDEX_NAME
    )
    row_count = 0
    last_word = ""

    # Hold one transaction so partial vectors or a missing index cannot become visible.
    with SYNC_ENGINE.begin() as connection:
        driver = connection.connection.driver_connection
        if not isinstance(driver, PsycopgConnection):
            raise TypeError("Embedding COPY requires the configured psycopg2 driver.")
        with driver.cursor() as cursor:
            cursor.execute(
                sql.SQL("LOCK TABLE {} IN EXCLUSIVE MODE").format(table_name)
            )
            if connection.scalar(select(Embeddings.word).limit(1)) is not None:
                raise ValueError(
                    "Embedding generation requires an empty ml.embeddings table."
                )
            vector_index.drop(connection)

            # Keyset pagination bounds host memory and avoids increasingly expensive SQL offsets.
            while words := list(
                connection.scalars(
                    select(Words.word)
                    .where(Words.word > last_word, Words.word.op("!~")(r"\s"))
                    .order_by(Words.word)
                    .limit(settings.chunk_size)
                )
            ):
                vectors = np.asarray(
                    model.encode(
                        words,
                        batch_size=settings.batch_size,
                        normalize_embeddings=provenance.normalized,
                        convert_to_numpy=True,
                        precision=provenance.precision,
                        show_progress_bar=False,
                    ),
                    dtype=np.float32,
                )
                if (
                    vectors.shape != (len(words), EMBEDDING_DIMENSION)
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError(
                        "The model returned incompatible or nonfinite embeddings."
                    )

                # Use PostgreSQL COPY and pgvector's serializer instead of individual INSERT statements.
                buffer = io.StringIO()
                csv.writer(buffer).writerows(
                    (word, Vector(vector).to_text())
                    for word, vector in zip(words, vectors)
                )
                buffer.seek(0)
                cursor.copy_expert(
                    sql.SQL(
                        "COPY {} (word, embedding) FROM STDIN WITH (FORMAT CSV)"
                    ).format(table_name),
                    buffer,
                )
                last_word = words[-1]
                row_count += len(words)
                print(f"Encoded and copied {row_count:,} words", flush=True)

            # Build the index once over the complete load and commit its provenance with the vectors.
            vector_index.create(connection)
            provenance.rows = row_count
            provenance.finished_at = datetime.now(UTC)
            report = provenance.model_dump_json(indent=2)
            cursor.execute(
                sql.SQL("COMMENT ON TABLE {} IS {}").format(
                    table_name, sql.Literal(report)
                )
            )

    settings.report.write_text(report + "\n")
    print(
        f"Committed {row_count:,} embeddings. Provenance: {settings.report}", flush=True
    )


if __name__ == "__main__":
    seed_embeddings(CliApp.run(EmbeddingSeedSettings))
