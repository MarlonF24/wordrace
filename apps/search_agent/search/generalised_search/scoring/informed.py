"""Rank paths using an estimate of the cost to reach the opposite endpoint.

Greedy search uses the estimate alone. A-star adds the cost of the path
so far. In Collide, the paths can meet before either reaches the other
endpoint, so the estimate can overstate the work needed for a meeting.
"""

from abc import abstractmethod
from collections.abc import Callable, Collection

from pydantic import PositiveFloat, validate_call
from search_agent.environment import CALL_VALIDATION
from search_agent.search.contracts import Finite, SearchPolicy

from ..contracts import SearchNode
from ..frontier import (
    BoundScorer,
    FrontierView,
    Scores,
)
from .contracts import (
    InformedScorer,
    Scorer,
)
from .heuristic.heuristic import (
    BoundHeuristic,
    Heuristic,
)
from .uninformed import UniformCostScorer


class _HeuristicBinding(BoundScorer):
    """Retain prepared estimates, a metric formula, and its request-specific promise."""

    def __init__(
        self,
        heuristic: BoundHeuristic,
        formula: Callable[[float, int, float], float],
        lower_bound: bool,
    ) -> None:
        """Retain the prepared heuristic, candidate formula, and total-cost guarantee."""
        self.heuristic, self.formula, self.lower_bound = heuristic, formula, lower_bound
        """heuristic: Remaining-cost predictor prepared for one fixed target and rule set.

        formula: Function combining candidate cost, move count, and the heuristic estimate.

        lower_bound: Whether this formula preserves the prepared heuristic's total-cost guarantee."""

    async def __call__(self, nodes: Collection[SearchNode]) -> Scores[SearchNode]:
        """Predict distinct words once and associate estimates with their path nodes."""
        estimates = await self.heuristic({node.word for node in nodes})
        return {
            node: self.formula(node.cost, node.depth, estimates[node.word])
            for node in nodes
        }

    @property
    def is_lower_bound_on_total_cost(self) -> bool:
        return self.lower_bound


class HeuristicScorer(InformedScorer):
    """Prepare h(word, opposite_root) and apply a candidate-metric formula."""

    def __init__(self, heuristic: Heuristic) -> None:
        """Retain a heuristic provider for separate binding to each frontier's rules and opposite root."""
        self.heuristic = heuristic
        """Provider prepared for the opposite root under each owning frontier's rules."""

    @abstractmethod
    def score_metrics(
        self, candidate_cost: float, candidate_depth: int, heuristic_score: float
    ) -> float:
        """Combine this path's cost/depth with its remaining-cost estimate."""
        ...

    def _preserves_lower_bound(self, heuristic: BoundHeuristic) -> bool:
        """Return whether the formula preserves the bound of its prepared heuristic."""
        return False

    async def bind_frontiers(
        self, own_frontier: FrontierView, opposing_frontier: FrontierView
    ) -> BoundScorer:
        """Capture only the opposite root and the owning reader's fixed constraints."""
        heuristic = await self.heuristic.bind_target(
            opposing_frontier.root_word, own_frontier.constraints
        )
        return _HeuristicBinding(
            heuristic, self.score_metrics, self._preserves_lower_bound(heuristic)
        )


class GreedyScorer(HeuristicScorer):
    """Prioritize remaining-cost estimates alone: f(n) = h(n)."""

    def score_metrics(
        self, candidate_cost: float, candidate_depth: int, heuristic_score: float
    ) -> float:
        return heuristic_score

    def _preserves_lower_bound(self, heuristic: BoundHeuristic) -> bool:
        """Preserve admissible remaining costs because accumulated costs are nonnegative."""
        return heuristic.is_admissible


class AStarScorer(HeuristicScorer):
    """Prioritize g(n) + weight * h(n), with finite positive weight.

    Positive weights up to one preserve admissible heuristic bounds.
    """

    @validate_call(config=CALL_VALIDATION)
    def __init__(
        self, heuristic: Heuristic, heuristic_weight: Finite[PositiveFloat] = 1.0
    ) -> None:
        """Configure a fixed-target heuristic and its positive, finite multiplier.

        Args:
            heuristic: Provider prepared separately for each active frontier's target
                and traversal rules. Binding supplies its admissibility guarantee.
            heuristic_weight: Multiplier of the remaining-cost estimate. Values above
                one may favor fast progress over finding the cheapest route."""
        super().__init__(heuristic)
        self.heuristic_weight = heuristic_weight
        """Finite positive multiplier of the remaining-cost estimate; values above one can sacrifice cheapest-route guarantees."""

    def score_metrics(
        self, candidate_cost: float, candidate_depth: int, heuristic_score: float
    ) -> float:
        return candidate_cost + self.heuristic_weight * heuristic_score

    def _preserves_lower_bound(self, heuristic: BoundHeuristic) -> bool:
        return heuristic.is_admissible and self.heuristic_weight <= 1.0


def make_policy_scorer(heuristic: Heuristic, policy: SearchPolicy) -> Scorer:
    """Construct the declared ordering without selecting or replacing its model."""
    if policy.ordering == "uniform_cost":
        return UniformCostScorer()
    if policy.ordering == "greedy":
        return GreedyScorer(heuristic)
    return AStarScorer(heuristic, policy.heuristic_weight)
