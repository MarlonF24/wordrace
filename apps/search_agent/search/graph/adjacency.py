"""Find the words reachable in one move under a game's rules.

We store each link twice. Search can ask both “Where can I go from dog?”
and “Which words lead to dog?” Each copy records the same dictionary
section, word form and part of speech from the original text. That way,
looking backwards still tests whether the forward move is allowed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl
from pydantic import BaseModel, ConfigDict

from search_agent.db.generated.dictionary import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints

from .artifacts import GraphIdentity

TAGGED_LAYOUT_FILENAME = "layout.json"
"""Completion record identifying the graph used to build both adjacency directions."""

RELATION_TAG_SHAPE = (2, len(SelectableLexicalKey), len(WinkPosTag))
"""Dimensions of the table that assigns a code to each kind of link.

The first index selects the displayed spelling (0) or its lemma (1).
The next two select the dictionary section and the part of speech.
"""


def allowed_tags(rules: EdgeConstraints) -> npt.NDArray[np.bool_]:
    """Return a table that answers whether a link with a given code is allowed.

    Each code in TaggedNeighbours.tags identifies a word form, a dictionary
    section and a part of speech. The table is True at that index when one
    occurrence meets all three conditions.

    Suppose a word appears as a noun in a definition and as a verb in a list
    of synonyms. A game that allows only verbs in definitions accepts neither
    occurrence.
    """
    # Each selected section allows the same set of parts of speech.
    fields = np.array(
        [field in rules.available_lexical_fields for field in SelectableLexicalKey]
    )
    allowed_parts_of_speech = np.array(
        [pos in rules.available_pos for pos in WinkPosTag]
    )

    # Keep word form as the outer dimension, matching prepare_tagged_edges.
    mask = np.zeros(RELATION_TAG_SHAPE, dtype=bool)
    mask[int(rules.lemmatized)] = fields[:, None] & allowed_parts_of_speech[None, :]
    return mask.ravel()


class TaggedAdjacencyLayout(BaseModel):
    """Identify the graph addressed by the six memory-mapped adjacency arrays."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    format_version: Literal[1] = 1
    """Version of the saved tagged-adjacency array layout."""
    graph: GraphIdentity
    """Identity of the graph from which these adjacency arrays were built."""

    @classmethod
    def read(cls, directory: Path) -> TaggedAdjacencyLayout:
        """Read required versioned metadata, rejecting legacy array directories."""
        path = directory / TAGGED_LAYOUT_FILENAME
        if not path.is_file():
            raise ValueError(
                f"Tagged graph layout is missing at {path}; regenerate graph assets."
            )
        return cls.model_validate_json(path.read_text())


class TaggedNeighbours(NamedTuple):
    """Look up links by word ID in one direction.

    A vertex is the ID of a word in nodes.parquet. If offsets starts with
    [0, 3, 3], the first three links belong to word 0 and word 1 has none.
    Each position in neighbours has a matching rule code in tags.
    """

    offsets: npt.NDArray[np.int64]
    """int64 boundaries, length vertex_count + 1; vertex v occupies
    neighbours[offsets[v]:offsets[v + 1]]."""
    neighbours: npt.NDArray[np.int32]
    """int32 IDs of adjacent vertices for each stored relation."""
    tags: npt.NDArray[np.uint16]
    """uint16 joint relation codes aligned with neighbours. Several labels
    can describe one neighbor; degree() counts that neighbor once."""

    def allowed_neighbours(
        self, vertex: int, allowed: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int32]:
        """Return each permitted neighbour ID once for a known word ID.

        Pass the table from allowed_tags. Several occurrences of the same
        word can match the rules, but they all lead to the same next word.
        """
        # Filter individual occurrences before combining links to the same word.
        section = slice(self.offsets[vertex], self.offsets[vertex + 1])
        permitted = allowed[self.tags[section]]
        return np.unique(self.neighbours[section][permitted])

    def degree(
        self, vertices: npt.NDArray[np.int64], allowed: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float32]:
        """Count distinct allowed neighbours for each input word, in input order.

        Missing words have negative IDs and count as zero. A repeated word
        gets the same count at each position in the returned feature array.
        """
        # Compute each distinct vertex once, then restore repeated request positions.
        unique, inverse = np.unique(vertices, return_inverse=True)
        counts = np.zeros(len(unique), dtype=np.float32)
        for position, vertex in enumerate(unique):
            if vertex < 0:
                continue
            counts[position] = len(self.allowed_neighbours(int(vertex), allowed))
        return counts[inverse]

    @classmethod
    def load(cls, directory: Path, direction: Literal["in", "out"]) -> TaggedNeighbours:
        """Map arrays and reject incompatible graph labels, dtypes, IDs, or offsets."""
        layout = TaggedAdjacencyLayout.read(directory)

        # Map immutable arrays without constructing a rule-filtered graph.
        offsets: npt.NDArray[np.int64] = np.load(
            directory / f"{direction}_offsets.npy", mmap_mode="r"
        )
        neighbours: npt.NDArray[np.int32] = np.load(
            directory / f"{direction}_neighbours.npy", mmap_mode="r"
        )
        tags: npt.NDArray[np.uint16] = np.load(
            directory / f"{direction}_tags.npy", mmap_mode="r"
        )
        result = cls(offsets, neighbours, tags)

        # Bounds are essential before vertex IDs and tags become array indices.
        if (
            any(values.ndim != 1 for values in result)
            or offsets.dtype != np.int64
            or neighbours.dtype != np.int32
            or tags.dtype != np.uint16
            or len(offsets) != layout.graph.vertex_count + 1
            or len(neighbours) != len(tags)
            or offsets[0] != 0
            or offsets[-1] != len(neighbours)
            or np.any(offsets[1:] < offsets[:-1])
            or np.any(neighbours < 0)
            or np.any(neighbours >= layout.graph.vertex_count)
            or np.any(tags >= np.prod(RELATION_TAG_SHAPE))
        ):
            raise ValueError(
                "Tagged adjacency has invalid dtypes, boundaries, vertex IDs, or relation codes."
            )
        return result


def prepare_tagged_edges(
    edges_path: Path, output: Path, identity: GraphIdentity
) -> None:
    """Write incoming/outgoing arrays for one verified graph into a new directory.

    Identical endpoint/tag rows collapse. Distinct labels remain independently
    filterable. Self-links are excluded because they cannot improve a positive-cost
    path. The layout is published after all six arrays have been written.
    """
    # Refuse to mix a completed or interrupted generation with another graph.
    identity.verify_edges(edges_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Tagged adjacency output must be new or empty: {output}.")
    output.mkdir(parents=True, exist_ok=True)
    part_of_speech_ids = {pos.value: index for index, pos in enumerate(WinkPosTag)}

    # Each saved code is an index into the flat array returned by allowed_tags.
    # NumPy lists all parts of speech for one section before moving to the
    # next section. It completes all sections for one word form before the next.
    relations = (
        pl.scan_parquet(edges_path)
        .filter(pl.col("source_id") != pl.col("target_id"))
        .select(
            "source_id",
            "target_id",
            (
                (pl.col("lemmatized") * len(SelectableLexicalKey) + pl.col("edge_type"))
                * len(WinkPosTag)
                + pl.col("target_pos").replace_strict(
                    part_of_speech_ids, return_dtype=pl.Int32
                )
            )
            .cast(pl.UInt16)
            .alias("tag"),
        )
        .unique()
        .collect(engine="streaming")
    )
    # Endpoint extrema validate the complete integer columns without scanning rows in Python.
    for column in ("source_id", "target_id"):
        values = relations[column]
        if not values.dtype.is_integer() or values.null_count():
            raise ValueError("Edge endpoints must be nonnull integer vertex IDs.")
        for endpoint in (values.min(), values.max()):
            if endpoint is not None and (
                not isinstance(endpoint, int)
                or not 0 <= endpoint < identity.vertex_count
            ):
                raise ValueError(
                    "Edge endpoints fall outside the exported vertex mapping."
                )

    # For reverse lookups, group by destination but keep each original code.
    for direction, source, target in (
        ("out", "source_id", "target_id"),
        ("in", "target_id", "source_id"),
    ):
        # Sorting puts all links for a word together. The cumulative counts
        # tell the reader where each group ends, even for words with no links.
        ordered = relations.sort(source, target, "tag")
        sources = ordered[source].to_numpy()
        offsets = np.concatenate(
            ([0], np.bincount(sources, minlength=identity.vertex_count).cumsum())
        ).astype(np.int64)
        np.save(output / f"{direction}_offsets.npy", offsets)
        np.save(
            output / f"{direction}_neighbours.npy",
            ordered[target].to_numpy().astype(np.int32),
        )
        np.save(
            output / f"{direction}_tags.npy",
            ordered["tag"].to_numpy().astype(np.uint16),
        )

    # Metadata is the completion record and carries the source graph's identity.
    layout = TaggedAdjacencyLayout(graph=identity)
    temporary = output / f".{TAGGED_LAYOUT_FILENAME}.tmp"
    temporary.write_text(layout.model_dump_json(indent=2) + "\n")
    temporary.replace(output / TAGGED_LAYOUT_FILENAME)
