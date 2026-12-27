"""Prepare queue-priority functions from both live frontier views.

Scoring determines ordering, while the algorithm calculates solution bounds and interprets meeting
semantics. Uninformed scoring describes a semantic promise to ignore domain state;
only the narrower path-metrics helper restricts its formula to cost and depth.
"""

from abc import ABC, abstractmethod

from search_agent.search.generalised_search.frontier import BoundScorer, FrontierView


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
