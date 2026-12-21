"""Read compact, jointly labelled dictionary adjacency without building filtered graphs.

A relation tag keeps word form, dictionary field and contextual POS together.
Their integer codes follow enum order. Both graph features and traversal use the
same arrays and legal-tag mask, preventing independent encodings from drifting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints

# Tag axes follow NumPy row order. False is displayed form, True is base form.
RELATION_TAG_SHAPE = (2, len(SelectableLexicalKey), len(WinkPosTag))


def allowed_tags(rules: EdgeConstraints) -> np.ndarray:
    """Encode joint field/POS conditions without mixing labels from different relations."""
    fields = np.array(
        [field in rules.available_lexical_fields for field in SelectableLexicalKey]
    )
    positions = np.array([pos in rules.available_pos for pos in WinkPosTag])
    # Keep word form as the outer dimension, matching prepare_tagged_edges.
    mask = np.zeros(RELATION_TAG_SHAPE, dtype=bool)
    mask[int(rules.lemmatized)] = fields[:, None] & positions[None, :]
    return mask.ravel()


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

    @classmethod
    def load(cls, directory: Path, direction: Literal["in", "out"]) -> TaggedNeighbours:
        """Map one direction and reject incompatible label order or array lengths.

        directory contains layout.json and the six in_/out_ NumPy files written
        by prepare_tagged_edges. Files must come from one trusted graph export.
        Full file checksums are verified separately when loading a serving manifest.
        """
        # Label IDs are meaningful only with the enum ordering used during export.
        layout = json.loads((directory / "layout.json").read_text())
        if layout["fields"] != [
            field.value for field in SelectableLexicalKey
        ] or layout["positions"] != [pos.value for pos in WinkPosTag]:
            raise ValueError(
                "Tagged edge labels differ from the current rule-mask vocabulary."
            )

        # Open portable arrays without allocating a complete filtered graph.
        result = cls(
            *(
                np.load(directory / f"{direction}_{name}.npy", mmap_mode="r")
                for name in ("offsets", "neighbours", "tags")
            )
        )
        if (
            any(
                values.ndim != 1
                for values in (result.offsets, result.neighbours, result.tags)
            )
            or len(result.offsets) != layout["vertices"] + 1
            or len(result.neighbours) != len(result.tags)
            or result.offsets[0] != 0
            or result.offsets[-1] != len(result.neighbours)
        ):
            raise ValueError(
                "Tagged adjacency arrays have inconsistent lengths or offsets."
            )
        return result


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
