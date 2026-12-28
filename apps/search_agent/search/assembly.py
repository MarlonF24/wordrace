"""Compose game objectives, resource lifetimes, and neutral traversal results.

The generalized engine receives prepared readers and scorers. DB-backed operations prepare
request-scoped readers and scorers here, while loaded models and graph arrays are
reused. Result conversion belongs here because construction selects directions.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

from search_agent.search.contracts import (
    EdgeConstraints,
    MeetingResult,
    SearchAlgorithms,
    SearchFunction,
    SearchPolicies,
)
from search_agent.search.generalised_search.algorithm import (
    GeneralisedShortestPathSearch,
)
from search_agent.search.generalised_search.link_lookup.array_lookup import ArrayGraph
from search_agent.search.generalised_search.link_lookup.contracts import LinkLookup
from search_agent.search.generalised_search.scoring import (
    UniformCostScorer,
    make_policy_scorer,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.contracts import (
    CostPredictor,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.heuristic import (
    PredictedCostHeuristic,
)


def convert_search_result[TSource, TDestination](
    search: SearchFunction[TSource], convert: Callable[[TSource], TDestination]
) -> SearchFunction[TDestination]:
    """Convert found neutral paths while preserving None and propagated exceptions."""

    async def converted(
        start: str, target: str, constraints: EdgeConstraints
    ) -> TDestination | None:
        """Run the configured operation and interpret its path directions."""
        result = await search(start, target, constraints)
        return convert(result) if result is not None else None

    return converted


def build_array_search(
    array_graph: ArrayGraph, *, max_expansions: int, timeout_seconds: float
) -> SearchAlgorithms:
    """Build model-free game searches over one shared, rule-independent snapshot."""
    # Regular paths join forward successors to reverse predecessors.
    regular = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
        array_graph.outgoing,
        array_graph.incoming,
        outgoing_work=array_graph.outgoing.estimate_work,
        incoming_work=array_graph.incoming.estimate_work,
    )
    collide = GeneralisedShortestPathSearch.collide(
        UniformCostScorer(),
        link_lookup=array_graph.outgoing,
        alternate_lanes=True,
        max_cost=math.inf,
    )

    # Bind one request allowance across the lanes of either game objective.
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


def build_database_search(
    *, max_expansions: int, timeout_seconds: float
) -> SearchAlgorithms:
    """Use live outgoing links with a session scoped to each complete operation."""

    async def search_meeting(
        start: str, target: str, constraints: EdgeConstraints, *, is_collide: bool
    ) -> MeetingResult | None:
        """Keep the session open until traversal and cancellation cleanup finish."""
        from search_agent.db.connections import ASYNC_SESSION_MAKER
        from search_agent.search.generalised_search.link_lookup.database_lookup import (
            DatabaseLinkLookup,
        )

        async with ASYNC_SESSION_MAKER() as session:
            lookup = DatabaseLinkLookup(session)
            factory = (
                GeneralisedShortestPathSearch.collide
                if is_collide
                else GeneralisedShortestPathSearch.one_way
            )
            search = factory(UniformCostScorer(), link_lookup=lookup, max_cost=math.inf)
            return await search.search(
                start,
                target,
                constraints,
                max_expansions,
                timeout_seconds=timeout_seconds,
            )

    return SearchAlgorithms(
        convert_search_result(
            partial(search_meeting, is_collide=False), MeetingResult.regular_result
        ),
        convert_search_result(
            partial(search_meeting, is_collide=True), MeetingResult.collide_result
        ),
    )


def build_learned_search(
    predictor: CostPredictor,
    policies: SearchPolicies,
    *,
    link_lookup: LinkLookup | None = None,
    max_expansions: int = 1000,
    timeout_seconds: float = math.inf,
) -> SearchAlgorithms:
    """Use one selected predictor with objective-specific ordering and request resources.

    link_lookup selects a saved outgoing reader when supplied; otherwise assembly
    constructs a live DB reader. This chooses an edge backend, never another model.
    The predictor retains shared model/assets; target caches live inside each bind.
    """

    async def search_meeting(
        start: str, target: str, constraints: EdgeConstraints, *, is_collide: bool
    ) -> MeetingResult | None:
        """Inject this request's session before preparing any heuristic target."""
        from search_agent.db.connections import ASYNC_SESSION_MAKER
        from search_agent.search.generalised_search.link_lookup.database_lookup import (
            DatabaseLinkLookup,
        )

        async with ASYNC_SESSION_MAKER() as session:
            policy = policies.collide if is_collide else policies.regular
            heuristic = PredictedCostHeuristic(
                predictor, session, unreachable_penalty=policy.unreachable_penalty
            )
            scorer = make_policy_scorer(heuristic, policy)
            lookup = (
                link_lookup if link_lookup is not None else DatabaseLinkLookup(session)
            )
            if is_collide:
                search = GeneralisedShortestPathSearch.collide(
                    scorer,
                    link_lookup=lookup,
                    max_cost=math.inf,
                    alternate_lanes=policies.collide.alternate_lanes,
                )
            else:
                search = GeneralisedShortestPathSearch.one_way(
                    scorer, link_lookup=lookup, max_cost=math.inf
                )
            return await search.search(
                start,
                target,
                constraints,
                max_expansions,
                timeout_seconds=timeout_seconds,
            )

    return SearchAlgorithms(
        convert_search_result(
            partial(search_meeting, is_collide=False), MeetingResult.regular_result
        ),
        convert_search_result(
            partial(search_meeting, is_collide=True), MeetingResult.collide_result
        ),
    )
