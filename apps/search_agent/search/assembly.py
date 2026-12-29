"""Build the two search functions the API calls for a game.

In a regular game, search follows links toward a fixed target. Some algorithms
also work backward from the target and reverse that part of the route.
In Collide both sides follow outgoing links until they meet at the same word.

The service can share a graph or a trained model across requests. Searches
that query PostgreSQL open a separate session for each request.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path

from search_agent.search.contracts import (
    EdgeConstraints,
    MeetingResult,
    SearchAlgorithms,
    SearchFunction,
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
from search_agent.search.generalised_search.scoring.heuristic.learned.heuristic import (
    PredictedCostHeuristic,
)


def convert_search_result[TSource, TDestination](
    search: SearchFunction[TSource], convert: Callable[[TSource], TDestination]
) -> SearchFunction[TDestination]:
    """Apply convert to a route when search finds one. Pass through None and errors."""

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
    """Use one saved graph for both modes. Each search gets its own limits.

    max_expansions counts words whose links we read across both sides.
    timeout_seconds limits exploration after the two sides are ready.
    """
    # A click from A to B also tells us A is a possible step before B.
    regular = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
        array_graph.outgoing,
        array_graph.incoming,
        outgoing_work=array_graph.outgoing.estimate_work,
        incoming_work=array_graph.incoming.estimate_work,
    )

    # In Collide both sides follow clicks. Give each side a turn to move.
    collide = GeneralisedShortestPathSearch.collide(
        UniformCostScorer(),
        link_lookup=array_graph.outgoing,
        alternate_lanes=True,
        max_cost=math.inf,
    )

    # Apply the same limits in both modes and return the paths each mode needs.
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
    manifest_path: Path,
    *,
    link_lookup: LinkLookup | None = None,
    max_expansions: int = 1000,
    timeout_seconds: float = math.inf,
) -> SearchAlgorithms:
    """Load one model and the instructions for using it in both game modes.

    The API and benchmarks use the same CPU setup. Supply link_lookup to
    follow links from a saved graph. Otherwise search reads them from
    PostgreSQL. Both setups can query the database for word vectors.
    """
    # Keep the training libraries out of processes that use uniform-cost search.
    import torch

    from search_agent.search.generalised_search.scoring.heuristic.learned.serving.config import (
        ServingManifest,
    )
    from search_agent.search.generalised_search.scoring.heuristic.learned.serving.predictor import (
        LearnedCostPredictor,
    )

    # Read once so the model and its search settings come from the same file
    # even if a deployment replaces the manifest while the model loads.
    manifest = ServingManifest.model_validate_json(manifest_path.read_text())
    predictor = LearnedCostPredictor.load(
        manifest, manifest_path.parent, torch.device("cpu")
    )
    policies = manifest.search

    async def search_meeting(
        start: str, target: str, constraints: EdgeConstraints, *, is_collide: bool
    ) -> MeetingResult | None:
        """Keep the session open until the last prediction and link lookup finish."""
        from search_agent.db.connections import ASYNC_SESSION_MAKER
        from search_agent.search.generalised_search.link_lookup.database_lookup import (
            DatabaseLinkLookup,
        )

        async with ASYNC_SESSION_MAKER() as session:
            # Both modes share the predictor but can rank its estimates differently.
            policy = policies.collide if is_collide else policies.regular
            heuristic = PredictedCostHeuristic(
                predictor, session, unreachable_penalty=policy.unreachable_penalty
            )
            scorer = make_policy_scorer(heuristic, policy)
            lookup = (
                link_lookup if link_lookup is not None else DatabaseLinkLookup(session)
            )

            # The database stores outgoing links. A regular search stops at the
            # fixed target, while Collide can follow links from either end.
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
