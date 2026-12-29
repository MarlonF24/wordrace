"""Decide which paths to explore first on one side of a search.

A scorer can inspect both sides through FrontierView. Lower scores go
first. The algorithm decides whether a score also proves that extending
a path cannot improve the best route found so far.
"""

from abc import ABC, abstractmethod

from ..frontier import BoundScorer, FrontierView


class Scorer(ABC):
    """Prepare an independent bound scorer for one active frontier."""

    @abstractmethod
    async def bind_frontiers(
        self, own_frontier: FrontierView, opposing_frontier: FrontierView
    ) -> BoundScorer:
        """Bind live context; stateless implementations may return themselves.

        The returned object's score guarantees apply for the lifetime of every
        queued score. Resources are injected into concrete providers by assembly.
        """
        ...


class UninformedScorer(Scorer):
    """Prioritize search without using domain-specific state information."""


class InformedScorer(Scorer):
    """Prioritize search using domain state, optionally through a pairwise heuristic."""
