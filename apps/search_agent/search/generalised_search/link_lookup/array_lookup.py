"""Bind shared tagged graph arrays to one traversal direction and request rules."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np
import numpy.typing as npt
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
    LookupWord,
)
from search_agent.search.generalised_search.contracts import SearchLink
from search_agent.search.generalised_search.frontier import BoundLinkLookup, LinkBatch
from search_agent.search.generalised_search.link_lookup.contracts import LinkLookup
from search_agent.search.graph.adjacency import (
    TaggedAdjacencyLayout,
    TaggedNeighbours,
    allowed_tags,
)
from search_agent.search.graph.artifacts import GraphIdentity


class BoundArrayLinkLookup(BoundLinkLookup):
    """Read unique neighbors under a precomputed immutable rule mask."""

    def __init__(
        self, lookup: ArrayLinkLookup, constraints: LinkLookupConstraints
    ) -> None:
        """Retain shared arrays and prepare the permitted joint relation codes once."""
        self.lookup = lookup
        """Shared arrays and word mappings for this reader's traversal direction."""
        self._constraints = constraints
        self.permitted: npt.NDArray[np.bool_] = allowed_tags(constraints)
        """Boolean table identifying the field/POS relation codes allowed by these rules."""

    @property
    def constraints(self) -> LinkLookupConstraints:
        return self._constraints

    async def __call__(self, source_words: Collection[LookupWord]) -> LinkBatch:
        """Read sorted unique neighbors, returning empty tuples for unknown words."""
        result: LinkBatch = {}
        for word in source_words:
            vertex = self.lookup.word_ids.get(word)
            if vertex is None:
                result[word] = ()
                continue

            # Each selected direction retains original labels before neighbor union.
            target_words: set[str] = set()
            for adjacency in self.lookup.adjacencies:
                section = slice(
                    adjacency.offsets[vertex], adjacency.offsets[vertex + 1]
                )
                selected = adjacency.neighbours[section][
                    self.permitted[adjacency.tags[section]]
                ]
                target_words.update(
                    self.lookup.words[int(target)] for target in np.unique(selected)
                )
            result[word] = tuple(SearchLink(target) for target in sorted(target_words))
        return result


class ArrayLinkLookup(LinkLookup):
    """Keep one fixed traversal direction over shared immutable dictionary arrays."""

    def __init__(
        self,
        words: tuple[str, ...],
        word_ids: dict[str, int],
        adjacencies: tuple[TaggedNeighbours, ...],
        direction: EdgeDirection,
    ) -> None:
        """Bind one direction without copying node identities or adjacency arrays."""
        self.words, self.word_ids = words, word_ids
        """words: Dictionary key at each exported vertex ID.

        word_ids: Vertex ID by dictionary key, shared across every direction."""
        self.adjacencies, self.direction = adjacencies, direction
        """adjacencies: Arrays read by this direction; BIDIRECTIONAL reads both.

        direction: Direction attached to every bound lookup's constraints."""

    def bind_constraints(self, rules: EdgeConstraints) -> BoundArrayLinkLookup:
        return BoundArrayLinkLookup(
            self, LinkLookupConstraints.from_rules(rules, self.direction)
        )

    def estimate_work(self, words: Collection[str]) -> int:
        """Estimate inspected tagged relations, including both scans for their union."""
        return sum(
            int(adjacency.offsets[vertex + 1] - adjacency.offsets[vertex])
            for word in words
            if (vertex := self.word_ids.get(word)) is not None
            for adjacency in self.adjacencies
        )


class ArrayGraph:
    """Share node identities and three direction-configured lookup factories.

    identity identifies the raw graph used to construct both adjacency directions.
    Rule binding creates only a small mask and reader; the graph is not filtered
    or copied per search request.
    """

    def __init__(
        self,
        identity: GraphIdentity,
        words: tuple[str, ...],
        incoming: TaggedNeighbours,
        outgoing: TaggedNeighbours,
    ) -> None:
        """Construct factories over aligned inputs verified by load()."""
        self.identity = identity
        """Content identity shared by the vocabulary and adjacency arrays."""
        word_ids = {word: vertex for vertex, word in enumerate(words)}
        self.outgoing = ArrayLinkLookup(
            words, word_ids, (outgoing,), EdgeDirection.OUTGOING
        )
        """Reader following original links from source to destination."""
        self.incoming = ArrayLinkLookup(
            words, word_ids, (incoming,), EdgeDirection.INCOMING
        )
        """Reader following original links from destination to source."""
        self.bidirectional = ArrayLinkLookup(
            words, word_ids, (incoming, outgoing), EdgeDirection.BIDIRECTIONAL
        )
        """Reader allowing both directions of each original link."""

    @classmethod
    def load(cls, nodes_path: Path, adjacency_dir: Path) -> ArrayGraph:
        """Load nodes and arrays only when their required graph identities match."""
        # Matching counts cannot establish that vertex IDs refer to the same words.
        identity = GraphIdentity.read(nodes_path.parent)
        nodes = identity.verify_nodes(nodes_path)
        if TaggedAdjacencyLayout.read(adjacency_dir).graph != identity:
            raise ValueError(
                "Nodes and tagged adjacency belong to different graph snapshots."
            )

        # Map the two shared directions once; BIDIRECTIONAL reads their union.
        incoming = TaggedNeighbours.load(adjacency_dir, "in")
        outgoing = TaggedNeighbours.load(adjacency_dir, "out")
        return cls(identity, tuple(nodes["word"].to_list()), incoming, outgoing)
