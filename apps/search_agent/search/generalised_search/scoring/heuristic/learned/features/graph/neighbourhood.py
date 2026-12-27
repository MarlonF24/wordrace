"""Find bounded, rule-compatible evidence for routes near a particular target.

Every observed connection is legal under the request's joint field/POS mask.
Truncated scans provide positive evidence. Their absence does not prove that a
route is missing. Completion flags let the model distinguish these situations.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from search_agent.search.contracts import EdgeDirection, LinkLookupConstraints
from search_agent.search.graph.adjacency import TaggedNeighbours, allowed_tags


class TargetNeighbourhood:
    """Gather directed route evidence using immutable tagged adjacency arrays.

    Attributes:
        incoming: Relations grouped by destination word.
        outgoing: Relations grouped by source word.
        scan_limit: Maximum stored relations inspected per word and stored direction.
        reverse_words: Maximum target predecessors expanded for three-move evidence.
        NAMES: Ordered output columns. Two-move counts identify retained source
            successors that link to the target. Three-move counts identify successors
            that reach the target in one or two further moves. Coverage divides
            those counts by the retained source or predecessor count. Completion
            flags report whether every stored relation in the relevant scan was read.
    """

    NAMES = (
        "target_direct_route_found",
        "target_log_two_move_routes",
        "target_two_move_source_coverage",
        "target_two_move_predecessor_coverage",
        "target_log_three_move_intermediates",
        "target_three_move_source_coverage",
        "target_source_scan_complete",
        "target_predecessor_scan_complete",
        "target_reverse_expansion_complete",
    )

    def __init__(
        self,
        incoming: TaggedNeighbours,
        outgoing: TaggedNeighbours,
        scan_limit: int = 512,
        reverse_words: int = 32,
    ) -> None:
        """Bind arrays and deterministic per-word/per-target work limits."""
        self.incoming, self.outgoing = incoming, outgoing
        self.scan_limit, self.reverse_words = scan_limit, reverse_words

    def _read(
        self, adjacency: TaggedNeighbours, vertex: int, permitted: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """Read distinct permitted neighbours, marking scans cut short by the limit."""
        if vertex < 0:
            return np.empty(0, dtype=np.int64), False
        start, stop = adjacency.offsets[vertex : vertex + 2]
        end = min(stop, start + self.scan_limit)
        selected = adjacency.neighbours[start:end][permitted[adjacency.tags[start:end]]]
        return np.unique(selected), end == stop

    def _read_traversal(
        self,
        vertex: int,
        permitted: np.ndarray,
        direction: EdgeDirection,
        *,
        reverse: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Read permitted neighbours in the requested traversal or its reverse.

        The scan limit applies independently to each stored adjacency direction.
        A union read is complete only when both constituent scans are complete.
        """
        # Reverse traversal swaps original predecessors and successors; the union is symmetric.
        if direction is EdgeDirection.BIDIRECTIONAL:
            adjacencies = (self.incoming, self.outgoing)
        else:
            outgoing = (direction is EdgeDirection.OUTGOING) != reverse
            adjacencies = (self.outgoing if outgoing else self.incoming,)

        # Deduplicate neighbours reached under several labels or both stored directions.
        reads = [self._read(adjacency, vertex, permitted) for adjacency in adjacencies]
        return np.unique(np.concatenate([words for words, _ in reads])), all(
            complete for _, complete in reads
        )

    def bind_target(
        self, target: int, rules: LinkLookupConstraints
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Prepare target predecessors once and cache source evidence within this query."""
        permitted = allowed_tags(rules)
        predecessors, target_complete = self._read_traversal(
            target, permitted, rules.edge_direction, reverse=True
        )

        # Expand a bounded predecessor prefix to discover legal three-move routes.
        reverse_complete = target_complete and len(predecessors) <= self.reverse_words
        blocks = [predecessors]
        for vertex in predecessors[: self.reverse_words]:
            previous, complete = self._read_traversal(
                int(vertex), permitted, rules.edge_direction, reverse=True
            )
            blocks.append(previous)
            reverse_complete &= complete
        reverse_two = np.unique(np.concatenate(blocks))
        cache: dict[int, np.ndarray] = {}

        def gather(sources: np.ndarray) -> np.ndarray:
            """Return bounded route observations, preserving the requested source order."""
            for source in np.unique(sources):
                vertex = int(source)
                if vertex in cache:
                    continue
                successors, source_complete = self._read_traversal(
                    vertex, permitted, rules.edge_direction
                )
                shared = len(
                    np.intersect1d(successors, predecessors, assume_unique=True)
                )
                near = len(np.intersect1d(successors, reverse_two, assume_unique=True))
                cache[vertex] = np.asarray(
                    (
                        target in successors,
                        np.log1p(shared),
                        shared / max(1, len(successors)),
                        shared / max(1, len(predecessors)),
                        np.log1p(near),
                        near / max(1, len(successors)),
                        source_complete,
                        target_complete,
                        reverse_complete,
                    ),
                    dtype=np.float32,
                )
            return np.stack([cache[int(source)] for source in sources])

        return gather

    def pairs(self, pairs: np.ndarray, rules: LinkLookupConstraints) -> np.ndarray:
        """Gather rows with several targets without sharing state across different rules."""
        result = np.empty((len(pairs), len(self.NAMES)), dtype=np.float32)
        for target in np.unique(pairs[:, 1]):
            selected = pairs[:, 1] == target
            result[selected] = self.bind_target(int(target), rules)(pairs[selected, 0])
        return result
