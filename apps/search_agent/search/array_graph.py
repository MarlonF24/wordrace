"""Adapt saved dictionary adjacency to the search engine's word-based readers.

An ArrayGraph maps one exported node vocabulary to incoming and outgoing readers.
Each reader filters joint relation tags for arbitrary field/POS/form settings.
Memory mapping avoids constructing a filtered graph or copying all edges per game.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.search.adjacency import TaggedNeighbours, allowed_tags
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.search import LinkBatch, SearchEdge


class ArrayLinkLookup:
    """Read neighbours in one direction from immutable, shared graph arrays.

    Attributes:
        words: Dictionary key at each vertex ID, shared with the opposite reader.
        word_ids: Vertex ID by dictionary key. Unknown words have no neighbours.
        adjacency: Relations grouped by the vertex from which traversal proceeds.
            The incoming reader groups predecessors by their original destination.
    """

    def __init__(
        self,
        words: tuple[str, ...],
        word_ids: dict[str, int],
        adjacency: TaggedNeighbours,
    ) -> None:
        """Bind aligned word identities and one direction without copying the arrays."""
        self.words, self.word_ids, self.adjacency = words, word_ids, adjacency

    def estimate_work(self, words: Collection[str]) -> int:
        """Count stored relations for known words before filtering for request rules.

        Multiple labels for one neighbour count separately because the reader
        must inspect them. Counts are an estimate of computation, not move costs.
        """
        offsets = self.adjacency.offsets
        return sum(
            int(offsets[vertex + 1] - offsets[vertex])
            for word in words
            if (vertex := self.word_ids.get(word)) is not None
        )

    async def __call__(
        self,
        source_words: Collection[str],
        /,
        *,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> LinkBatch:
        """Return unique neighbours under the rules, using no database operations.

        Keys must already satisfy LookupWord. The session follows LinkLookup's
        contract and is unused. Return empty tuples for words outside the snapshot.
        """
        permitted = allowed_tags(edge_constraints)
        adjacency = self.adjacency
        result: LinkBatch = {}
        for word in source_words:
            vertex = self.word_ids.get(word)
            if vertex is None:
                result[word] = ()
                continue

            # Select joint labels before deduplicating alternate relations to one word.
            section = slice(adjacency.offsets[vertex], adjacency.offsets[vertex + 1])
            selected = adjacency.neighbours[section][permitted[adjacency.tags[section]]]
            result[word] = tuple(
                SearchEdge(self.words[int(v)]) for v in np.unique(selected)
            )
        return result


class ArrayGraph:
    """Keep both traversal directions for one saved, rule-independent dictionary.

    Attributes:
        outgoing: Successor reader in the original directed graph.
        incoming: Predecessor reader over the same vertex IDs and relation labels.
    """

    def __init__(self, outgoing: ArrayLinkLookup, incoming: ArrayLinkLookup) -> None:
        """Bind aligned readers. Normal construction uses load() to verify the assets."""
        if (
            outgoing.word_ids is not incoming.word_ids
            or outgoing.words is not incoming.words
        ):
            raise ValueError("Both array readers must share the same word mapping.")
        self.outgoing, self.incoming = outgoing, incoming

    @classmethod
    def load(cls, nodes_path: Path, adjacency_dir: Path) -> ArrayGraph:
        """Load node identities and both directions from one trusted graph export.

        nodes_path is a Parquet with unique word keys and contiguous node_id values
        starting at zero. adjacency_dir contains the files from prepare_tagged_edges.
        Word coverage is the export's vocabulary and includes no implicit DB lookup.
        """
        # One mapping must address the same rows in both adjacency directions.
        nodes = pl.read_parquet(nodes_path).sort("node_id")
        if not np.array_equal(
            nodes["node_id"].to_numpy(), np.arange(len(nodes))
        ) or nodes["word"].n_unique() != len(nodes):
            raise ValueError("Graph nodes require unique words and contiguous IDs.")
        words = tuple(nodes["word"].to_list())
        word_ids = dict(zip(words, range(len(words))))

        # Map graph arrays once. Each query supplies its own legal relation mask.
        incoming, outgoing = (
            TaggedNeighbours.load(adjacency_dir, direction)
            for direction in ("in", "out")
        )
        if (
            len(incoming.offsets) != len(words) + 1
            or len(outgoing.offsets) != len(words) + 1
        ):
            raise ValueError("Adjacency and node files use different vertex counts.")
        return cls(
            ArrayLinkLookup(words, word_ids, outgoing),
            ArrayLinkLookup(words, word_ids, incoming),
        )
