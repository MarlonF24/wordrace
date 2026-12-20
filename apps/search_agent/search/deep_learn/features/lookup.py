"""Provide graph inputs for arbitrary rule masks using two shared background graphs.

A rule mask is the selection of dictionary fields and parts of speech allowed by
`EdgeConstraints`. A background graph contains all fields and parts of speech for
one word-form setting. Reference words are fixed vertices whose distances help
describe positions in that background graph. Local measurements count neighbours
that remain legal under the particular request's rules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.features.graph import GraphFeatureIndex


class GraphFeatureSettings(BaseModel):
    """Select inputs that remain defined for every valid set of game rules.

    Attributes:
        landmarks: Number of fixed reference words whose distances are read from
            each background graph. The same ordered references are used for every request.
        filtered_local: Include the number of distinct legal predecessors and
            successors of each word, plus indicators that either count is zero.
            Predecessors link to a word. Successors can be reached from that word.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    landmarks: int = Field(default=32, ge=1)
    filtered_local: bool = True


@dataclass
class TaggedNeighbours:
    """Store one direction of adjacency as arrays grouped by the source vertex.

    Attributes:
        offsets: Array of length number_of_vertices + 1. Relations for vertex v
            occupy neighbours[offsets[v]:offsets[v + 1]].
        neighbours: Opposite endpoint ID for each stored relation.
        tags: Integer code for the word form, dictionary field and part of speech
            of each relation. `allowed_tags` selects these codes together so that
            labels from different relations cannot accidentally satisfy one rule.
            Multiple labels can describe the same neighbour. `degree` counts it once.
    """

    offsets: np.ndarray
    neighbours: np.ndarray
    tags: np.ndarray

    def degree(self, vertices: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """Count distinct allowed neighbours. ID -1 represents a missing dictionary word."""
        # Compute each distinct vertex once because batches often repeat a fixed target.
        unique, inverse = np.unique(vertices, return_inverse=True)
        counts = np.zeros(len(unique), dtype=np.float32)
        for position, vertex in enumerate(unique):
            if vertex < 0:
                continue
            section = slice(self.offsets[vertex], self.offsets[vertex + 1])
            selected = self.neighbours[section][allowed[self.tags[section]]]
            counts[position] = len(np.unique(selected))
        # Restore the requested order, including repeated targets and unknown IDs.
        return counts[inverse]


def allowed_tags(rules: EdgeConstraints) -> np.ndarray:
    """Encode joint field/POS conditions without mixing labels from different relations."""
    fields = np.array(
        [field in rules.available_lexical_fields for field in SelectableLexicalKey]
    )
    positions = np.array([pos in rules.available_pos for pos in WinkPosTag])
    # Keep word form as the outer dimension, matching prepare_tagged_edges.
    mask = np.zeros((2, len(fields), len(positions)), dtype=bool)
    mask[int(rules.lemmatized)] = fields[:, None] & positions[None, :]
    return mask.ravel()


def prepare_tagged_edges(edges_path: Path, output: Path, vertices: int) -> None:
    """Write portable adjacency arrays once, without enumerating rule combinations.

    Files use NumPy's memory-mappable format. Identical endpoint/tag rows are
    collapsed, while distinct labels on the same pair remain available for filtering.
    The output directory must be new or belong to an interrupted identical preparation.
    """
    output.mkdir(parents=True, exist_ok=True)
    positions = {pos.value: index for index, pos in enumerate(WinkPosTag)}
    # Store the joint tag so selecting definition+noun cannot accept a synonym+noun
    # relation combined with a definition+verb relation on the same edge.
    relations = (
        pl.scan_parquet(edges_path)
        .filter(pl.col("source_id") != pl.col("target_id"))
        .select(
            "source_id",
            "target_id",
            (
                (pl.col("lemmatized") * len(SelectableLexicalKey) + pl.col("edge_type"))
                * len(WinkPosTag)
                + pl.col("target_pos").replace_strict(positions, return_dtype=pl.Int32)
            )
            .cast(pl.UInt16)
            .alias("tag"),
        )
        .unique()
        .collect(engine="streaming")
    )

    # A reverse copy makes filtered incoming degree proportional to that word's
    # neighbours rather than requiring a scan over the complete dictionary.
    for direction, source, target in (
        ("out", "source_id", "target_id"),
        ("in", "target_id", "source_id"),
    ):
        ordered = relations.sort(source, target, "tag")
        sources = ordered[source].to_numpy()
        offsets = np.concatenate(
            ([0], np.bincount(sources, minlength=vertices).cumsum())
        ).astype(np.int64)
        np.save(output / f"{direction}_offsets.npy", offsets)
        np.save(
            output / f"{direction}_neighbours.npy",
            ordered[target].to_numpy().astype(np.int32),
        )
        np.save(output / f"{direction}_tags.npy", ordered["tag"].to_numpy())
    (output / "layout.json").write_text(
        json.dumps(
            {
                "fields": [field.value for field in SelectableLexicalKey],
                "positions": [pos.value for pos in WinkPosTag],
                "vertices": vertices,
            },
            indent=2,
        )
    )


def _load_background(path: Path, count: int) -> GraphFeatureIndex:
    """Retain only the requested reference prefix so small models also use less RAM."""
    index = GraphFeatureIndex.load(path)
    index.schema(count)
    return GraphFeatureIndex(
        index.local,
        index.components,
        np.ascontiguousarray(index.forward[:, :count]),
        np.ascontiguousarray(index.reverse[:, :count]),
        index.landmarks[:count].copy(),
    )


class GraphFeatureLookup:
    """Gather shared background information and rule-filtered local measurements.

    Attributes:
        raw: Distances to/from fixed reference words and groups of mutually
            reachable words in the background graph for displayed words.
        lemma: The same measurements for word base forms, such as eat for eats.
        incoming: Tagged reverse adjacency, memory mapped rather than fully copied.
        outgoing: Tagged forward adjacency, using the same joint-tag definition.
        spec: Number of reference words and whether to count neighbours allowed
            by the current rules. See `GraphFeatureSettings`.
    """

    def __init__(
        self,
        raw: GraphFeatureIndex,
        lemma: GraphFeatureIndex,
        incoming: TaggedNeighbours,
        outgoing: TaggedNeighbours,
        spec: GraphFeatureSettings,
    ) -> None:
        """Bind fixed graph tables and a validated input specification."""
        # Both forms must address the same dictionary words by vertex ID.
        if len(raw.local) != len(lemma.local):
            raise ValueError("Background graphs must share the same vertex IDs.")
        raw.schema(spec.landmarks)
        lemma.schema(spec.landmarks)
        self.raw, self.lemma = raw, lemma
        self.incoming, self.outgoing, self.spec = incoming, outgoing, spec

    @classmethod
    def load(cls, directory: Path, spec: GraphFeatureSettings) -> GraphFeatureLookup:
        """Read shared indices and map compact adjacency files produced during preparation."""
        # Stored label codes depend on enum order. Reject a different vocabulary.
        layout = json.loads((directory / "tagged/layout.json").read_text())
        if layout["fields"] != [
            field.value for field in SelectableLexicalKey
        ] or layout["positions"] != [pos.value for pos in WinkPosTag]:
            raise ValueError(
                "Tagged edge labels differ from the current rule-mask vocabulary."
            )
        # Map adjacency files without copying the complete edge store into RAM.
        incoming, outgoing = (
            TaggedNeighbours(
                *(
                    np.load(
                        directory / "tagged" / f"{direction}_{name}.npy", mmap_mode="r"
                    )
                    for name in ("offsets", "neighbours", "tags")
                )
            )
            for direction in ("in", "out")
        )
        # Retain the requested reference prefix and verify the shared vertex count.
        raw, lemma = (
            _load_background(directory / f"{name}.npz", spec.landmarks)
            for name in ("raw", "lemma")
        )
        if layout["vertices"] != len(raw.local):
            raise ValueError(
                "Tagged edges and backgrounds use different vertex mappings."
            )
        return cls(raw, lemma, incoming, outgoing, spec)

    def schema(self) -> tuple[str, ...]:
        """Name the shared-background columns separately from exact filtered-local columns."""
        columns = [
            "background_" + name for name in self.raw.schema(self.spec.landmarks)
        ]
        if self.spec.filtered_local:
            columns.extend(
                f"{side}_allowed_{name}"
                for side in ("source", "target")
                for name in (
                    "log_in_degree",
                    "log_out_degree",
                    "no_predecessors",
                    "no_successors",
                )
            )
        return tuple(columns)

    def pairs(self, pairs: np.ndarray, rules: EdgeConstraints) -> np.ndarray:
        """Compute identical training/serving inputs for any mask, including empty selections."""
        # Background values deliberately keep their unrestricted-graph meaning.
        index = self.lemma if rules.lemmatized else self.raw
        background = index.pairs(pairs, self.spec.landmarks)
        if not self.spec.filtered_local:
            return background

        # Local values use only edges permitted by the actual requested rules.
        allowed = allowed_tags(rules)
        vertices = pairs.ravel()
        incoming = self.incoming.degree(vertices, allowed).reshape(pairs.shape)
        outgoing = self.outgoing.degree(vertices, allowed).reshape(pairs.shape)
        local = np.column_stack(
            [
                value[:, side]
                for side in (0, 1)
                for value in (
                    np.log1p(incoming),
                    np.log1p(outgoing),
                    incoming == 0,
                    outgoing == 0,
                )
            ]
        )
        return np.column_stack((background, local)).astype(np.float32)
