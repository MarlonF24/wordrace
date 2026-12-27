"""Immutable search-path records and the authoritative transition-cost minimum."""

from __future__ import annotations

from typing import Annotated, NamedTuple

from pydantic import Field, NonNegativeInt
from search_agent.search.contracts import LookupWord

MIN_EDGE_COST = 1.0

# Validation boundaries share these contracts; tuple construction itself is unchecked.
type PathCost = Annotated[float, Field(ge=0, allow_inf_nan=False)]
type TransitionCost = Annotated[float, Field(ge=MIN_EDGE_COST, allow_inf_nan=False)]


class SearchNode(NamedTuple):
    """Store a word reached during search and the path used to reach it.

    A new path to the same word creates another node. Following ``parent``
    references reconstructs this particular path back to its initial word.

    Attributes:
        word: Dictionary word reached by this path: state(n)
        cost: Sum of move costs from the initial word: g(n)
        depth: Number of moves from the initial word: d(n)
        parent: Previous node on this path, or ``None`` for the initial word.
    """

    word: LookupWord
    cost: PathCost
    depth: NonNegativeInt
    parent: SearchNode | None = None

    @property
    def path(self) -> tuple[str, ...]:
        """Return the complete root-to-node word path."""
        word_to_root: list[str] = []
        node: SearchNode | None = self
        while node is not None:
            word_to_root.append(node.word)
            node = node.parent
        return tuple(reversed(word_to_root))


class SearchLink(NamedTuple):
    """Represent one step in the reader's traversal direction.

    Attributes:
        target: Neighbour reached in the configured traversal direction. Incoming
            readers return a predecessor in the original directed graph.
        cost: Finite transition cost no smaller than ``MIN_EDGE_COST``. Link
            readers must uphold this contract.
    """

    target: LookupWord
    cost: TransitionCost = MIN_EDGE_COST
