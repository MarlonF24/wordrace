"""Identify one exported dictionary graph and validate its portable file format.

Vertex IDs belong to one graph snapshot. A graph identity records the exact node
and edge files and the enum order used by numeric relation labels. Derived arrays
retain this identity so equally sized graphs cannot silently exchange vertex IDs.
"""

from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeInt,
    StringConstraints,
    model_validator,
)

from search_agent.db.generated.dictionary import SelectableLexicalKey, WinkPosTag

GRAPH_DATA_DIR = Path(__file__).parent / "data"
"""Default directory holding the exported dictionary graph snapshot."""
GRAPH_NODES_FILENAME = "nodes.parquet"
"""Filename of the exported vertex table within a graph directory."""
GRAPH_TAGGED_DIRECTORY = "tagged"
"""Where the compact graph stores incoming and outgoing links and their game rules."""
GRAPH_EDGES_FILENAME = "edges.parquet"
"""Filename of the exported edge table within a graph directory."""
GRAPH_IDENTITY_FILENAME = "graph.json"
"""Filename of the graph version and content-digest manifest."""
GRAPH_WORD_WHITESPACE_PATTERN = r"\s"
"""Whitespace pattern used to exclude vocabulary keys from the playable graph."""
REQUIRED_NODE_COLUMNS = frozenset({"node_id", "word"})
"""Columns every exported vertex table must provide."""
REQUIRED_EDGE_COLUMNS = frozenset(
    {"source_id", "target_id", "edge_type", "lemmatized", "target_pos"}
)
"""Columns every exported edge table must provide."""
type Sha256Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
"""Lowercase hexadecimal SHA-256 digest identifying an artifact's contents."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a complete file without retaining its bytes."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_graph_nodes(path: Path) -> pl.DataFrame:
    """Read unique lowercase vertices with contiguous IDs and whitespace-free words.

    The returned rows are sorted by node_id. Empty and isolated vocabularies are
    valid. Missing columns, nulls, invalid words, and gaps in IDs are rejected.
    """
    # Validate vocabulary before consumers use row positions as vertex IDs.
    nodes = pl.read_parquet(path)
    missing = REQUIRED_NODE_COLUMNS.difference(nodes.columns)
    if missing:
        raise ValueError(
            f"Graph nodes at {path} lack required columns: {sorted(missing)}."
        )
    nodes = nodes.sort("node_id")
    if (
        nodes.select("node_id", "word").null_count().sum_horizontal().item() != 0
        or not nodes["node_id"].dtype.is_integer()
        or not np.array_equal(nodes["node_id"].to_numpy(), np.arange(len(nodes)))
        or nodes["word"].dtype != pl.String
        or nodes["word"].n_unique() != len(nodes)
    ):
        raise ValueError(
            "Graph nodes require unique words and contiguous integer IDs starting at zero."
        )

    # Export vocabulary is a projection of Words, independent of stored embeddings.
    invalid = nodes.filter(
        (pl.col("word") == "")
        | pl.col("word").str.contains(GRAPH_WORD_WHITESPACE_PATTERN)
        | (pl.col("word") != pl.col("word").str.to_lowercase())
    )
    if len(invalid):
        raise ValueError(
            "Exported graph words must be nonempty, lowercase, and contain no whitespace."
        )
    return nodes


class GraphIdentity(BaseModel):
    """Describe the exact graph files and numeric relation-label vocabulary.

    Compact and model bundles can omit the edge Parquet while retaining its digest
    as provenance. They verify their node file and derived arrays against this identity.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    format_version: Literal[1] = 1
    """Version of the graph identity and export contract."""
    nodes_sha256: Sha256Digest
    """Digest of the node Parquet, including its word-to-ID mapping."""
    edges_sha256: Sha256Digest
    """Digest of the tagged edge Parquet from the same DB snapshot."""
    vertex_count: NonNegativeInt
    """Number of exported words, including isolated vertices."""
    relation_count: NonNegativeInt
    """Number of stored tagged edge rows before traversal deduplication."""
    lexical_fields: tuple[str, ...] = tuple(
        field.value for field in SelectableLexicalKey
    )
    """Dictionary field names in numeric edge_type order."""
    parts_of_speech: tuple[str, ...] = tuple(pos.value for pos in WinkPosTag)
    """Contextual POS names in the order used by relation tags."""

    @model_validator(mode="after")
    def require_current_label_order(self) -> Self:
        """Reject relation codes whose meanings differ from this application's enums."""

        # Verify enum ordering before interpreting numeric field and POS codes.
        if self.lexical_fields != tuple(
            field.value for field in SelectableLexicalKey
        ) or self.parts_of_speech != tuple(pos.value for pos in WinkPosTag):
            raise ValueError(
                "Graph relation labels differ from the current enum order; rebuild graph assets."
            )
        return self

    @classmethod
    def from_files(cls, nodes_path: Path, edges_path: Path) -> GraphIdentity:
        """Identify completed Parquets after validating the exported node mapping."""
        # Record actual row counts and bytes rather than trusting a producer's estimate.
        nodes = read_graph_nodes(nodes_path)
        edge_schema = pl.read_parquet_schema(edges_path)
        missing = REQUIRED_EDGE_COLUMNS.difference(edge_schema)

        # Require the complete relation schema before recording the graph identity.
        if missing:
            raise ValueError(f"Graph edges lack required columns: {sorted(missing)}.")
        relations = pl.scan_parquet(edges_path).select(pl.len()).collect().item()
        return cls(
            nodes_sha256=sha256_file(nodes_path),
            edges_sha256=sha256_file(edges_path),
            vertex_count=len(nodes),
            relation_count=int(relations),
        )

    @classmethod
    def read(cls, directory: Path) -> GraphIdentity:
        """Read the required graph.json completion record from an artifact directory."""
        path = directory / GRAPH_IDENTITY_FILENAME
        if not path.is_file():
            raise ValueError(
                f"Graph identity is missing at {path}; regenerate graph assets."
            )
        return cls.model_validate_json(path.read_text())

    def write(self, directory: Path) -> None:
        """Publish the completion record after all graph files have been written."""
        # Rename the complete JSON so readers cannot observe a partial identity file.
        temporary = directory / f".{GRAPH_IDENTITY_FILENAME}.tmp"
        temporary.write_text(self.model_dump_json(indent=2) + "\n")
        temporary.replace(directory / GRAPH_IDENTITY_FILENAME)

    def verify_nodes(self, path: Path) -> pl.DataFrame:
        """Verify file identity and node semantics, returning rows in vertex-ID order."""

        # Verify file bytes before trusting the metadata describing this graph generation.
        if sha256_file(path) != self.nodes_sha256:
            raise ValueError(
                "Node file differs from its graph identity; rebuild aligned graph assets."
            )
        nodes = read_graph_nodes(path)

        # Match the verified node file to the vertex count recorded in its identity.
        if len(nodes) != self.vertex_count:
            raise ValueError("Graph identity records a different vertex count.")
        return nodes

    def verify_edges(self, path: Path) -> None:
        """Reject an edge Parquet from a different graph snapshot."""

        # Match the edge file bytes to the export identified by this metadata.
        if sha256_file(path) != self.edges_sha256:
            raise ValueError(
                "Edge file differs from its graph identity; rebuild aligned graph assets."
            )

        # Keep relation counts consistent with the identified source file.
        if (
            pl.scan_parquet(path).select(pl.len()).collect().item()
            != self.relation_count
        ):
            raise ValueError("Graph identity records a different relation count.")
