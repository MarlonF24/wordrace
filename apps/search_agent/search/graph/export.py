"""Turn the links stored by the game into files the search service can read.

Run the export command against PostgreSQL first. It assigns a number to
every nonempty word without whitespace, even words with no links. It then
saves links whose source and destination both have numbers in this export.

The compact command reads those files offline. It groups links by source
and by destination so search can quickly look up both directions.
"""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import igraph as ig
import polars as pl
import typer
from psycopg2.extensions import connection as PsycopgConnection
from sqlalchemy import Integer, Table, func, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.sql import Select

from search_agent.db.connections import SYNC_ENGINE
from search_agent.db.generated.dictionary import (
    Dictionary,
    DummyTable,
    SelectableLexicalKey,
    Words,
)

from .adjacency import prepare_tagged_edges
from .artifacts import (
    GRAPH_DATA_DIR,
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
    GRAPH_TAGGED_DIRECTORY,
    GRAPH_WORD_WHITESPACE_PATTERN,
    GraphIdentity,
)


def graph_node_query() -> Select[tuple[int, str]]:
    """Number the words in spelling order, starting at zero for each export.

    A new word can shift every ID after it. Use this same query to number
    both ends of each link while the database snapshot is still open.
    """
    return select(
        (func.row_number().over(order_by=Words.word) - 1)
        .cast(Integer)
        .label("node_id"),
        Words.word,
    ).where(Words.word != "", Words.word.op("!~")(GRAPH_WORD_WHITESPACE_PATTERN))


def graph_edge_query() -> str:
    """Read links between exported words and keep the rules for each occurrence.

    For example, target_pos describes how the destination word appeared
    in the source text. The destination's own entry may list other uses.
    """
    node_sql = str(graph_node_query().compile(compile_kwargs={"literal_binds": True}))
    dictionary_table = Dictionary.__table__
    if not isinstance(dictionary_table, Table):
        raise TypeError("Dictionary must map a database table.")
    dictionary_name = dictionary_table.fullname
    enum_column = DummyTable.selectable_lexical_keys_dummy
    enum_type = f"{enum_column.type.schema}.{enum_column.type.name}"

    # Inlining retains vocabulary statistics for the target join. Both mappings
    # use the same word ordering and repeatable-read snapshot.
    return f"""
    WITH nodes AS NOT MATERIALIZED ({node_sql}),
    enum_map AS (
        SELECT value::text AS name, (idx - 1)::SMALLINT AS id
        FROM unnest(enum_range(NULL::{enum_type})) WITH ORDINALITY AS enums(value, idx)
    )
    SELECT
        source.node_id AS source_id,
        target.node_id AS target_id,
        fields.id AS edge_type,
        (forms.link_field = 'lemma')::INTEGER AS lemmatized,
        positions.pos AS target_pos
    FROM {dictionary_name} AS d
    JOIN nodes AS source ON source.word = d.word
    CROSS JOIN LATERAL jsonb_each(d.all_links) AS forms(link_field, lexical_fields)
    CROSS JOIN LATERAL jsonb_each(forms.lexical_fields) AS links(relation, pos_values)
    JOIN enum_map AS fields ON fields.name = links.relation
    CROSS JOIN LATERAL jsonb_each(links.pos_values) AS positions(pos, targets)
    -- One array owns each form/field/POS relation. Deduplicate normalized words
    -- within that array so the complete graph needs no global aggregation.
    CROSS JOIN LATERAL (
        SELECT DISTINCT lower(value) AS word
        FROM jsonb_array_elements_text(positions.targets) AS elements(value)
    ) AS tokens
    JOIN nodes AS target ON target.word = tokens.word
    WHERE forms.link_field IN ('word', 'lemma')
    """


def _verify_database_field_order(connection: Connection) -> None:
    """Ensure exported numeric field IDs match the enum meanings recorded in metadata."""
    enum_type = DummyTable.selectable_lexical_keys_dummy.type
    values = tuple(
        connection.execute(
            text(
                "SELECT e.enumlabel FROM pg_enum e JOIN pg_type t ON t.oid = e.enumtypid "
                "JOIN pg_namespace n ON n.oid = t.typnamespace "
                "WHERE n.nspname = :schema AND t.typname = :name ORDER BY e.enumsortorder"
            ),
            {"schema": enum_type.schema, "name": enum_type.name},
        ).scalars()
    )
    if values != tuple(field.value for field in SelectableLexicalKey):
        raise ValueError(
            "Database dictionary-field enum order differs from generated schema types."
        )


def _prepare_output_directory(output_dir: Path) -> None:
    """Refuse to mix graph files, even if a previous build stopped halfway."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Graph export output must be new or empty: {output_dir}.")
    output_dir.mkdir(parents=True, exist_ok=True)


def export_graph(output_dir: Path) -> GraphIdentity:
    """Write nodes, edges, and their identity from one read-only database snapshot.

    output_dir must be new or empty. graph.json is published only after both files
    succeed. A failed export leaves no completion record and can never be loaded
    as a valid graph. Embeddings are neither queried nor required. Edge rows pass
    through a temporary CSV file in output_dir so the database driver never holds
    the complete edge set in Python memory. Reserve disk space for that file.
    """
    # Keep the new word IDs separate from any previous export.
    _prepare_output_directory(output_dir)

    # Both row-number mappings observe the same vocabulary and dictionary version.
    with (
        SYNC_ENGINE.connect().execution_options(
            isolation_level="REPEATABLE READ"
        ) as connection,
        connection.begin(),
    ):
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        _verify_database_field_order(connection)
        nodes = pl.read_database(query=graph_node_query(), connection=connection)
        nodes.write_parquet(output_dir / GRAPH_NODES_FILENAME, compression="zstd")

        # COPY bounds driver memory; Polars streams the temporary rows into Parquet.
        driver = connection.connection.driver_connection
        if not isinstance(driver, PsycopgConnection):
            raise TypeError("Graph export requires the configured psycopg2 driver.")
        with TemporaryDirectory(prefix=".edges-", dir=output_dir) as temporary:
            csv_path = Path(temporary) / "edges.csv"
            with driver.cursor() as cursor, csv_path.open("w") as stream:
                cursor.copy_expert(
                    f"COPY ({graph_edge_query()}) TO STDOUT WITH (FORMAT CSV, HEADER true)",
                    stream,
                )

            # Keep relation types explicit while converting the staged rows in bounded batches.
            pl.scan_csv(
                csv_path,
                schema={
                    "source_id": pl.Int32,
                    "target_id": pl.Int32,
                    "edge_type": pl.Int16,
                    "lemmatized": pl.Int16,
                    "target_pos": pl.String,
                },
            ).sink_parquet(output_dir / GRAPH_EDGES_FILENAME, compression="zstd")

    # Identify the actual output bytes and publish the successful generation last.
    identity = GraphIdentity.from_files(
        output_dir / GRAPH_NODES_FILENAME, output_dir / GRAPH_EDGES_FILENAME
    )
    identity.write(output_dir)
    return identity


def preview_graph_data(data_dir: Path, num_rows: int = 10) -> None:
    """Print bounded samples from one completed graph export without DB access."""
    identity = GraphIdentity.read(data_dir)
    identity.verify_nodes(data_dir / GRAPH_NODES_FILENAME)
    identity.verify_edges(data_dir / GRAPH_EDGES_FILENAME)
    for filename in (GRAPH_NODES_FILENAME, GRAPH_EDGES_FILENAME):
        print(filename)
        print(pl.scan_parquet(data_dir / filename).head(num_rows).collect())


def export_graph_for_gephi(output_dir: Path) -> None:
    """Write a two-hop outgoing apple neighborhood from a verified graph export."""
    identity = GraphIdentity.read(output_dir)
    nodes = identity.verify_nodes(output_dir / GRAPH_NODES_FILENAME)
    identity.verify_edges(output_dir / GRAPH_EDGES_FILENAME)
    edges = pl.read_parquet(output_dir / GRAPH_EDGES_FILENAME)

    # Visualization combines relation labels and both word forms intentionally.
    graph = ig.Graph(
        n=len(nodes),
        edges=edges.select("source_id", "target_id").to_numpy(),
        directed=True,
    )
    graph.vs["name"] = nodes["word"].to_list()
    root = nodes.filter(pl.col("word") == "apple")["node_id"][0]
    neighborhood = graph.subgraph(
        graph.neighborhood(vertices=root, order=2, mode="out")
    )
    neighborhood.write_graphml(str(output_dir / "apple_neighborhood.graphml"))


cli = typer.Typer(no_args_is_help=True)
"""Typer command-line application exposing this module's commands."""


@cli.command("export")
def export_command(output_dir: Path = GRAPH_DATA_DIR) -> None:
    """Export the current database graph into a new directory."""
    identity = export_graph(output_dir)
    print(
        f"Exported {identity.vertex_count:,} vertices and {identity.relation_count:,} tagged relations to {output_dir}."
    )


@cli.command("compact")
def compact_command(data_dir: Path, output_dir: Path) -> None:
    """Build the files for SEARCH_GRAPH_DIR from an existing export.

    Give the export directory first and a new or empty directory second.
    If the build stops early, leave the service on its previous graph.
    """
    # Keep the exact file bytes so the API can check the word IDs against graph.json.
    identity = GraphIdentity.read(data_dir)
    nodes = data_dir / GRAPH_NODES_FILENAME
    identity.verify_nodes(nodes)
    _prepare_output_directory(output_dir)
    copyfile(nodes, output_dir / GRAPH_NODES_FILENAME)

    # Publish graph.json only after verifying the links and writing both directions.
    prepare_tagged_edges(
        data_dir / GRAPH_EDGES_FILENAME, output_dir / GRAPH_TAGGED_DIRECTORY, identity
    )
    identity.write(output_dir)
    print(f"Prepared {identity.vertex_count:,} words for search in {output_dir}.")


@cli.command("preview")
def preview_command(
    data_dir: Path = GRAPH_DATA_DIR, rows: int = typer.Option(10, min=1)
) -> None:
    """Preview a completed graph export."""
    preview_graph_data(data_dir, rows)


if __name__ == "__main__":
    cli()
