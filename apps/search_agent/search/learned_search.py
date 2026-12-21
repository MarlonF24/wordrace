"""Construct independent regular and Collide searches around one cost predictor."""

from __future__ import annotations

import math
from functools import partial

from search_agent.search.assembly import convert_search_result
from search_agent.search.contracts import (
    MeetingResult,
    SearchAlgorithms,
    SearchPolicies,
)
from search_agent.search.deep_learn.serving.predictor import CostPredictor
from search_agent.search.scoring import PredictedCostHeuristic, make_policy_scorer
from search_agent.search.search import (
    GeneralisedShortestPathSearch,
    LinkLookup,
    get_links,
)


def build_learned_search(
    predictor: CostPredictor,
    policies: SearchPolicies,
    *,
    link_lookup: LinkLookup = get_links,
    max_expansions: int = 1000,
    timeout_seconds: float = math.inf,
) -> SearchAlgorithms:
    """Build the two algorithms with separate ordering and shared model predictions.

    link_lookup supplies the outgoing links used by both configurations.
    max_expansions and timeout_seconds are bound to each returned callable with
    functools.partial. Paths have no additional cost cap.
    Policy settings belong to deployment configuration, independently of the model.
    """
    # Bind each mode's own heuristic adjustment and queue ordering.
    regular_scorer = make_policy_scorer(
        PredictedCostHeuristic(
            predictor, unreachable_penalty=policies.regular.unreachable_penalty
        ),
        policies.regular,
    )
    collide_scorer = make_policy_scorer(
        PredictedCostHeuristic(
            predictor, unreachable_penalty=policies.collide.unreachable_penalty
        ),
        policies.collide,
    )

    # Assembly knows the reader directions and converts neutral answers for each API.
    regular = GeneralisedShortestPathSearch.one_way(
        regular_scorer, link_lookup=link_lookup, max_cost=math.inf
    )
    collide = GeneralisedShortestPathSearch.collide(
        collide_scorer,
        link_lookup=link_lookup,
        max_cost=math.inf,
        alternate_lanes=policies.collide.alternate_lanes,
    )
    return SearchAlgorithms(
        convert_search_result(
            partial(
                regular.search,
                max_expansions=max_expansions,
                timeout_seconds=timeout_seconds,
            ),
            MeetingResult.regular_result,
        ),
        convert_search_result(
            partial(
                collide.search,
                max_expansions=max_expansions,
                timeout_seconds=timeout_seconds,
            ),
            MeetingResult.collide_result,
        ),
    )
