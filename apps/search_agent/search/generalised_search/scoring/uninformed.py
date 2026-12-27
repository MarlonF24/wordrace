"""Implement path-metric priorities without domain-state or target-node arguments."""

import random
from abc import abstractmethod
from collections.abc import Collection

from search_agent.search.generalised_search.contracts import MIN_EDGE_COST, SearchNode
from search_agent.search.generalised_search.frontier import (
    BoundScorer,
    FrontierView,
    Scores,
)
from search_agent.search.generalised_search.scoring.contracts import UninformedScorer


class PathMetricsScorer(UninformedScorer, BoundScorer):
    """Adapt a cost/depth formula to stateless batch scoring and frontier binding."""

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
