"""Construct independent regular and Collide searches around one cost predictor."""

from __future__ import annotations

from search_agent.search.contracts import SearchAlgorithms, SearchPolicies
from search_agent.search.deep_learn.serving.predictor import CostPredictor
from search_agent.search.scoring import PredictedCostHeuristic, make_policy_scorer
from search_agent.search.search import CollideShortestPathSearch, RegularShortestPathSearch


def build_learned_search(
    predictor: CostPredictor, policies: SearchPolicies
) -> SearchAlgorithms[RegularShortestPathSearch, CollideShortestPathSearch]:
    """Build the two algorithms with separate ordering and shared model predictions.

    The expansion budget bounds each operation. Paths have no additional cost cap.
    Policy settings belong to deployment configuration, independently of the model.
    """
    # Bind each mode's own heuristic adjustment and queue ordering.
    regular_scorer = make_policy_scorer(
        PredictedCostHeuristic(predictor, unreachable_penalty=policies.regular.unreachable_penalty),
        policies.regular,
    )
    collide_scorer = make_policy_scorer(
        PredictedCostHeuristic(predictor, unreachable_penalty=policies.collide.unreachable_penalty),
        policies.collide,
    )

    # Lane alternation is accepted exclusively by the Collide implementation.
    return SearchAlgorithms(
        RegularShortestPathSearch(regular_scorer, max_cost=float("inf")),
        CollideShortestPathSearch(
            collide_scorer,
            max_cost=float("inf"),
            alternate_lanes=policies.collide.alternate_lanes,
        ),
    )
