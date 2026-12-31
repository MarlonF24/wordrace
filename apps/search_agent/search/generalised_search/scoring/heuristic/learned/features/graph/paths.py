"""Describe legal routes through fixed reference words using bounded path witnesses.

A witness is an actual path, its length and the dictionary-field/POS bits required
by its edges. A request can reuse that path whenever its rules permit every bit.
Absence of a compatible stored path means unknown, rather than unreachable.
Four construction graphs provide alternative paths. They are ingredients of the
index, not a list of supported request configurations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
)
from search_agent.search.graph.adjacency import (
    RELATION_TAG_SHAPE,
    TaggedNeighbours,
    allowed_tags,
)
from search_agent.search.graph.artifacts import GRAPH_TAGGED_DIRECTORY
from search_agent.search.network_analysis.analysis import load_network
from search_agent.search.profiles import (
    ALL_LEXICAL_FIELDS,
    ALL_POS,
    COLLIDE_AVAILABLE_POS,
    GLOSSES_ONLY,
)

from .index import (
    WORD_FORMS,
    GraphFeatureIndex,
)

# This value marks an absent path in uint16 storage. Longer paths remain unknown.
ABSENT_PATH = np.iinfo(np.uint16).max
"""Stored marker indicating that no bounded reference-path witness was recorded."""
# Longer witnesses remain unknown, bounding offline propagation work.
MAX_WITNESS_MOVES = 128
"""Maximum number of moves recorded in each bounded reference-path witness."""


def required_bits(
    fields: frozenset[SelectableLexicalKey], positions: frozenset[WinkPosTag]
) -> np.uint32:
    """Encode field/POS selections in separate parts of one 30-bit signature."""
    value = sum(
        1 << index
        for index, field in enumerate(SelectableLexicalKey)
        if field in fields
    )
    value |= sum(
        1 << (len(SelectableLexicalKey) + index)
        for index, pos in enumerate(WinkPosTag)
        if pos in positions
    )
    return np.uint32(value)


@dataclass
class PathWitnesses:
    """Map bounded reference paths for each dictionary vertex."""

    requirements: np.ndarray
    """uint32 array indexed by vertex, word form, direction,
    reference and construction graph. Direction 0 goes from reference to
    word. Direction 1 goes from word to reference."""
    lengths: np.ndarray
    """Matching uint16 path lengths, with ABSENT_PATH for missing paths."""
    references: np.ndarray
    """Reference vertex IDs for raw and base-form graphs, in background order."""

    @classmethod
    def load(cls, directory: Path) -> PathWitnesses:
        """Map arrays and validate the label vocabulary used by stored signatures."""
        layout = json.loads((directory / "layout.json").read_text())
        if layout["fields"] != [
            field.value for field in SelectableLexicalKey
        ] or layout["positions"] != [pos.value for pos in WinkPosTag]:
            raise ValueError(
                "Path-witness signatures use a different label vocabulary."
            )
        return cls(
            np.load(directory / "requirements.npy", mmap_mode="r"),
            np.load(directory / "lengths.npy", mmap_mode="r"),
            np.asarray(layout["references"]),
        )

    @staticmethod
    def endpoint_names(count: int) -> tuple[str, ...]:
        """Name one word's distances and availability flags for each reference."""
        return tuple(
            f"witness_{direction}_{reference}_{value}"
            for direction in ("from_reference", "to_reference")
            for value in ("log_length", "available")
            for reference in range(count)
        )

    @staticmethod
    def names(count: int) -> tuple[str, ...]:
        """Name both endpoints followed by the shared legal-route bound and its flag."""
        return tuple(
            f"{side}_{name}"
            for side in ("source", "target")
            for name in PathWitnesses.endpoint_names(count)
        ) + ("witness_log_route_bound", "witness_route_available")

    def values(
        self, pairs: np.ndarray, rules: LinkLookupConstraints, count: int
    ) -> np.ndarray:
        """Gather compatible paths and the shortest retained route through any reference.

        A finite joint bound certifies that a legal route exists. It is an upper
        bound on its shortest possible length, not an admissible A-star heuristic.
        """
        # Reject witnesses whose required field or POS is absent from the requested rules.
        vertices = pairs.ravel()
        safe = vertices.clip(0)
        signature = required_bits(rules.available_lexical_fields, rules.available_pos)
        requirements = self.requirements[safe, int(rules.lemmatized), :, :count, :]
        lengths = self.lengths[safe, int(rules.lemmatized), :, :count, :]
        permitted = ((requirements & signature) == requirements) & (
            lengths != ABSENT_PATH
        )
        permitted[vertices < 0] = False
        best = np.where(permitted, lengths.astype(np.float32), np.inf).min(axis=-1)

        # Keep each endpoint independent so IQE can consume the same word representation.
        endpoint = np.column_stack(
            [
                value[:, direction]
                for direction in (0, 1)
                for value in (
                    np.log1p(np.where(np.isfinite(best), best, 0)),
                    np.isfinite(best),
                )
            ]
        )
        endpoint = endpoint.reshape(len(pairs), 2, -1)
        distances = best.reshape(len(pairs), 2, 2, count)
        # Select a legal source-to-reference and reference-to-target witness for this traversal.
        # Endpoint columns above retain their original directed-graph meanings.
        if rules.edge_direction is EdgeDirection.OUTGOING:
            source_to_reference, reference_to_target = (
                distances[:, 0, 1],
                distances[:, 1, 0],
            )
        elif rules.edge_direction is EdgeDirection.INCOMING:
            source_to_reference, reference_to_target = (
                distances[:, 0, 0],
                distances[:, 1, 1],
            )
        else:
            source_to_reference = distances[:, 0].min(axis=1)
            reference_to_target = distances[:, 1].min(axis=1)
        bound = (source_to_reference + reference_to_target).min(axis=-1)
        available = np.isfinite(bound)
        return np.column_stack(
            (
                endpoint[:, 0],
                endpoint[:, 1],
                np.log1p(np.where(available, bound, 0)),
                available,
            )
        ).astype(np.float32)


def prepare_path_witnesses(graph_dir: Path, tables: Path, count: int) -> None:
    """Build four real reference paths per direction/form using native BFS and NumPy.

    The construction graphs use all fields or glosses, with all POS or content POS.
    Requests remain arbitrary: every retained path carries its own actual labels.
    Building never enumerates request masks. Files become visible together after
    completion, and the complete marker prevents reusing an interrupted table.
    """
    output = tables / "paths"
    output.mkdir(exist_ok=True)
    if (output / "complete.json").exists():
        return
    indices = [GraphFeatureIndex.load(tables / f"{name}.npz") for name in WORD_FORMS]
    vertices = len(indices[0].local)
    bases = [
        (fields, positions)
        for fields in (ALL_LEXICAL_FIELDS, GLOSSES_ONLY)
        for positions in (ALL_POS, COLLIDE_AVAILABLE_POS)
    ]
    shape = (vertices, 2, 2, count, len(bases))
    masks = np.lib.format.open_memmap(
        output / "requirements.npy", mode="w+", dtype=np.uint32, shape=shape
    )
    lengths = np.lib.format.open_memmap(
        output / "lengths.npy", mode="w+", dtype=np.uint16, shape=shape
    )
    masks[:] = 0
    lengths[:] = ABSENT_PATH
    tag_bits = np.array(
        [
            (1 << ((tag // len(WinkPosTag)) % len(SelectableLexicalKey)))
            | (1 << (len(SelectableLexicalKey) + tag % len(WinkPosTag)))
            for tag in range(int(np.prod(RELATION_TAG_SHAPE)))
        ],
        dtype=np.uint32,
    )

    # To retrace a shortest path from a word to a reference, inspect links
    # in the opposite direction. All rule combinations share these two arrays.
    directory = tables / GRAPH_TAGGED_DIRECTORY
    predecessors = (
        (TaggedNeighbours.load(directory, "in"), "out"),
        (TaggedNeighbours.load(directory, "out"), "in"),
    )

    # Each legal BFS graph has the same vertex IDs as the unrestricted background.
    for form, index in enumerate(indices):
        for basis, (fields, positions) in enumerate(bases):
            rules = EdgeConstraints(
                lemmatized=bool(form),
                available_lexical_fields=fields,
                available_pos=positions,
            )
            graph = load_network(rules, graph_dir)
            for direction, (links, mode) in enumerate(predecessors):
                offsets, neighbours, tags = links
                destinations = np.repeat(
                    np.arange(vertices, dtype=np.int32), np.diff(offsets)
                )
                legal = allowed_tags(rules)[tags]
                for reference, root in enumerate(index.landmarks[:count]):
                    distance = np.asarray(
                        graph.distances(source=[int(root)], mode=mode)[0],
                        dtype=np.float32,
                    )
                    valid = (
                        legal
                        & np.isfinite(distance[neighbours])
                        & (distance[neighbours] + 1 == distance[destinations])
                    )
                    eligible = np.flatnonzero(valid)
                    owners = destinations[eligible]
                    first = (
                        np.concatenate(([True], owners[1:] != owners[:-1]))
                        if len(owners)
                        else np.empty(0, dtype=bool)
                    )
                    chosen = eligible[first]
                    parent = np.full(vertices, -1, dtype=np.int32)
                    step = np.zeros(vertices, dtype=np.uint32)
                    parent[destinations[chosen]] = neighbours[chosen]
                    step[destinations[chosen]] = tag_bits[tags[chosen]]

                    # Distance strictly decreases along parents, making signature propagation acyclic.
                    cumulative = np.zeros(vertices, dtype=np.uint32)
                    reachable = np.isfinite(distance) & (distance <= MAX_WITNESS_MOVES)
                    for depth in range(1, int(distance[reachable].max()) + 1):
                        selected = np.flatnonzero(distance == depth)
                        if np.any(parent[selected] < 0):
                            raise ValueError(
                                "A reachable witness vertex has no valid predecessor."
                            )
                        cumulative[selected] = (
                            cumulative[parent[selected]] | step[selected]
                        )
                    masks[:, form, direction, reference, basis] = cumulative
                    lengths[reachable, form, direction, reference, basis] = distance[
                        reachable
                    ].astype(np.uint16)
                    masks.flush()
                    lengths.flush()
                print(
                    f"Path witnesses complete: form={form}, basis={basis}, direction={direction}",
                    flush=True,
                )
                del destinations, legal
            del graph
    layout = {
        "fields": [field.value for field in SelectableLexicalKey],
        "positions": [pos.value for pos in WinkPosTag],
        "references": [index.landmarks[:count].tolist() for index in indices],
        "count": count,
    }
    (output / "layout.json").write_text(json.dumps(layout, indent=2))
    (output / "complete.json").write_text(
        json.dumps({"references": count, "construction_graphs": len(bases)})
    )
