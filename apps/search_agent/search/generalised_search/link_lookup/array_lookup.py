"""Look up legal moves in the saved graph without querying PostgreSQL.

ArrayGraph.load_compact opens the directory built by the compact command. Choose outgoing to follow a click,
incoming to find words that lead here, or bidirectional to allow either.
Call bind_constraints with the game rules to reuse that choice for a search.
"""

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
from search_agent.search.graph.adjacency import (
    TaggedAdjacencyLayout,
    TaggedNeighbours,
    allowed_tags,
)
from search_agent.search.graph.artifacts import (
    GRAPH_NODES_FILENAME,
    GRAPH_TAGGED_DIRECTORY,
    GraphIdentity,
)

from ..contracts import SearchLink
from ..frontier import BoundLinkLookup, LinkBatch
from .contracts import LinkLookup


class BoundArrayLinkLookup(BoundLinkLookup):
    """List each reachable word once using the rules chosen for this search."""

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

            # A word may be reachable in both directions. Return one move for it.
            target_words: set[str] = set()
            for adjacency in self.lookup.adjacencies:
                neighbours = adjacency.allowed_neighbours(vertex, self.permitted)
                target_words.update(
                    self.lookup.words[int(target)] for target in neighbours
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
        """Choose the allowed link codes once for all batches in this search."""
        return BoundArrayLinkLookup(
            self, LinkLookupConstraints.from_rules(rules, self.direction)
        )

    def estimate_work(self, words: Collection[str]) -> int:
        """Count the links we would inspect before filtering by the game rules.

        A word with many links costs more to read even if few are allowed.
        The search uses this count to choose which side to explore next.
        """
        return sum(
            int(adjacency.offsets[vertex + 1] - adjacency.offsets[vertex])
            for word in words
            if (vertex := self.word_ids.get(word)) is not None
            for adjacency in self.adjacencies
        )


class ArrayGraph:
    """Look up words by number and follow links in either direction.

    All searches share the same words and links. Each search picks which
    kinds of links to follow, so changing the game rules needs no new graph.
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
    def load_compact(cls, directory: Path) -> ArrayGraph:
        """Open the graph that the compact command prepared for the search API."""
        return cls.load(
            directory / GRAPH_NODES_FILENAME, directory / GRAPH_TAGGED_DIRECTORY
        )

    @classmethod
    def load(cls, nodes_path: Path, adjacency_dir: Path) -> ArrayGraph:
        """Read the word list and links, which experiments may store separately.

        Reject links built from a different graph. Otherwise the same number
        could refer to one word in the list and another in the links.
        """
        # Check the word list against graph.json before trusting it to describe the links.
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
