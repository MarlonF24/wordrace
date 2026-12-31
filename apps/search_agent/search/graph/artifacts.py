"""Identify one exported dictionary graph and validate its portable file format.

Vertex IDs belong to one graph snapshot. A graph identity records the exact node
and edge files and the enum order used by numeric relation labels. Derived arrays
retain this identity so equally sized graphs cannot silently exchange vertex IDs.
"""

from __future__ import annotations

from hashlib import file_digest, sha256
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
# A stored link uses numbers for its field and part of speech. Writing and
# reading a graph must agree on which name each number represents.
LEXICAL_FIELDS = tuple(field.value for field in SelectableLexicalKey)
PARTS_OF_SPEECH = tuple(pos.value for pos in WinkPosTag)

type Sha256Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
"""Lowercase hexadecimal SHA-256 digest identifying an artifact's contents."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a complete file without retaining its bytes."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_graph_nodes(path: Path) -> pl.DataFrame:
    """Read the words that players can visit in an exported dictionary.

    Args:
        path: Parquet file with word and node_id columns.

    Returns:
        Rows sorted so that row 0 describes word ID 0, and so on. The file
        may be empty and may include words with no links.

    Raises:
        ValueError: A required column is absent, IDs have gaps or duplicates,
            or a word is missing, repeated, empty, mixed case or contains whitespace.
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

    # The game can follow links only to single words in their stored lowercase spelling.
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
    """Identify which words and links belong together in a dictionary export.

    Word 42 can mean something different in a later export. Checking only the
    number of words would let a search combine the wrong words and links.
    Even when a model ships without the original edge file, it records the
    file's digest so we can identify the export used for training.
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
    lexical_fields: tuple[str, ...] = LEXICAL_FIELDS
    """Dictionary field names in numeric edge_type order."""
    parts_of_speech: tuple[str, ...] = PARTS_OF_SPEECH
    """Contextual POS names in the order used by relation tags."""

    @property
    def snapshot_id(self) -> str:
        """Return a stable identifier covering the vocabulary, edges and relation labels."""
        return sha256(self.model_dump_json().encode()).hexdigest()

    @model_validator(mode="after")
    def require_current_label_order(self) -> Self:
        """Reject relation codes whose meanings differ from this application's enums."""

        # Verify enum ordering before interpreting numeric field and POS codes.
        if (
            self.lexical_fields != LEXICAL_FIELDS
            or self.parts_of_speech != PARTS_OF_SPEECH
        ):
            raise ValueError(
                "Graph relation labels differ from the current enum order; rebuild graph assets."
            )
        return self

    @classmethod
    def from_files(cls, nodes_path: Path, edges_path: Path) -> GraphIdentity:
        """Record the contents and size of a dictionary export.

        Args:
            nodes_path: Parquet file mapping word IDs to words.
            edges_path: Parquet file describing links between those IDs.

        Returns:
            Counts and digests for these files. Call write() to save them.

        Raises:
            ValueError: The word mapping is invalid or a required link column
                is missing. This check does not validate each individual link."""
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
        """Load graph.json from a directory containing an exported graph.

        Args:
            directory: Folder where write() saved the identity.

        Returns:
            The recorded identity. Call verify_nodes() or verify_edges() to
            check the contents of the corresponding file.

        Raises:
            ValueError: The record is missing, invalid or uses different labels."""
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
        """Read the words for this particular graph.

        Args:
            path: Candidate nodes.parquet file.

        Returns:
            One row per word in ID order.

        Raises:
            ValueError: The file differs from the export, contains invalid
                words or IDs, or has the wrong number of rows."""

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
        """Check the links before using them with this graph's word IDs.

        Args:
            path: Candidate edges.parquet file.

        Raises:
            ValueError: Its contents or row count differ from the recorded export."""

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
