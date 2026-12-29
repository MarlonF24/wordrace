"""Describe one possible step and the path used to reach a word.

A SearchLink gives the destination and cost of a single step. A SearchNode
remembers the previous node so the search can reconstruct an entire route.
"""

from __future__ import annotations

from typing import Annotated, NamedTuple

from pydantic import Field, NonNegativeInt
from search_agent.search.contracts import LookupWord

MIN_EDGE_COST = 1.0
"""Minimum cost of any reader step; each dictionary move costs one unit."""

# Validation boundaries share these contracts; tuple construction itself is unchecked.
type PathCost = Annotated[float, Field(ge=0, allow_inf_nan=False)]
"""Finite nonnegative cost accumulated along a path from its root."""
type TransitionCost = Annotated[float, Field(ge=MIN_EDGE_COST, allow_inf_nan=False)]
"""Finite cost of one reader step, at least MIN_EDGE_COST."""


class SearchNode(NamedTuple):
    """Store a word reached during search and the path used to reach it.

    A new path to the same word creates another node. Following ``parent``
    references reconstructs this particular path back to its initial word.
    """

    word: LookupWord
    """Dictionary word reached by this path: state(n)"""
    cost: PathCost
    """Sum of move costs from the initial word: g(n)"""
    depth: NonNegativeInt
    """Number of moves from the initial word: d(n)"""
    parent: SearchNode | None = None
    """Previous node on this path, or ``None`` for the initial word."""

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
    """Represent one step in the reader's traversal direction."""

    target: LookupWord
    """Neighbour reached in the configured traversal direction. Incoming
    readers return a predecessor in the original directed graph."""
    cost: TransitionCost = MIN_EDGE_COST
    """Finite transition cost no smaller than ``MIN_EDGE_COST``. Link
    readers must uphold this contract."""
