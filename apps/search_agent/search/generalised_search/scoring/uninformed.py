"""Rank paths without estimating the remaining distance to a word.

For example, uniform cost prefers the cheapest path so far. Breadth
first prefers the fewest moves. These agree when every move costs one.
"""

import random
from abc import abstractmethod
from collections.abc import Collection

from ..contracts import MIN_EDGE_COST, SearchNode
from ..frontier import (
    BoundScorer,
    FrontierView,
    Scores,
)
from .contracts import UninformedScorer


class PathMetricsScorer(UninformedScorer, BoundScorer):
    """Score each candidate using just its cost and number of moves so far."""

    @abstractmethod
    def score_metrics(self, candidate_cost: float, candidate_depth: int) -> float:
        """Return the priority using only accumulated cost and move count."""
        ...

    async def bind_frontiers(
        self, own_frontier: FrontierView, opposing_frontier: FrontierView
    ) -> BoundScorer:
        """Reuse this stateless scorer without retaining either live frontier."""
        return self

    async def __call__(self, nodes: Collection[SearchNode]) -> Scores[SearchNode]:
        """Score each supplied path using its own metrics."""
        return {node: self.score_metrics(node.cost, node.depth) for node in nodes}


class UniformCostScorer(PathMetricsScorer):
    """Expand paths in ascending accumulated-cost order: f(n) = g(n)."""

    def score_metrics(self, candidate_cost: float, candidate_depth: int) -> float:
        return candidate_cost

    @property
    def is_upper_bounded_by_current_cost(self) -> bool:
        return True

    @property
    def is_lower_bound_on_total_cost(self) -> bool:
        return True


class BreadthFirstScorer(PathMetricsScorer):
    """Expand paths with fewer moves first; weighted graphs need not yield cheapest routes."""

    def score_metrics(self, candidate_cost: float, candidate_depth: int) -> float:
        return float(candidate_depth)

    @property
    def is_upper_bounded_by_current_cost(self) -> bool:
        return MIN_EDGE_COST >= 1.0

    @property
    def is_lower_bound_on_total_cost(self) -> bool:
        return self.is_upper_bounded_by_current_cost


class DepthFirstScorer(PathMetricsScorer):
    """Prefer deeper queued paths through f(n) = -depth(n)."""

    def score_metrics(self, candidate_cost: float, candidate_depth: int) -> float:
        return -float(candidate_depth)

    @property
    def is_upper_bounded_by_current_cost(self) -> bool:
        return True

    @property
    def is_lower_bound_on_total_cost(self) -> bool:
        return True


class RandomScorer(PathMetricsScorer):
    """Assign independent priorities in [0, 1), with no cost-bound promises."""

    def score_metrics(self, candidate_cost: float, candidate_depth: int) -> float:
        return random.random()
