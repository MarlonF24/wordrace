"""Convert neutral traversal results at the boundary that selects graph directions.

The traversal's readers determine how its two paths should be interpreted.
Deployment supplies that interpretation, while igraph's already assembled bound
methods can be used directly as SearchFunction values.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

from search_agent.search.array_graph import ArrayGraph
from search_agent.search.contracts import (
    EdgeConstraints,
    MeetingResult,
    SearchAlgorithms,
    SearchFunction,
)
from search_agent.search.scoring import UniformCostScorer
from search_agent.search.search import GeneralisedShortestPathSearch


def build_array_search(
    graph: ArrayGraph, *, max_expansions: int, timeout_seconds: float
) -> SearchAlgorithms:
    """Assemble both game objectives over one shared, rule-independent snapshot.

    Regular search follows successors from the start and predecessors from the
    target. Collide follows successors from both endpoints, seeking a shared word.
    Every stored edge costs one move. Each request shares max_expansions between
    its lanes and returns its cheapest discovered result within timeout_seconds.
    Bounds can finish search earlier when no cheaper result remains possible.
    """
    # Reverse traversal finds a route to the target without reversing legal moves.
    regular = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
        graph.outgoing,
        graph.incoming,
        outgoing_work=graph.outgoing.estimate_work,
        incoming_work=graph.incoming.estimate_work,
    )

    # Both Collide paths must follow legal outgoing links to their meeting word.
    collide = GeneralisedShortestPathSearch.collide(
        UniformCostScorer(),
        link_lookup=graph.outgoing,
        alternate_lanes=True,
        max_cost=math.inf,
    )

    # Bind resource limits once and interpret paths according to the readers above.
    return SearchAlgorithms(
        regular=convert_search_result(
            partial(
                regular.search,
                max_expansions=max_expansions,
                timeout_seconds=timeout_seconds,
            ),
            MeetingResult.regular_result,
        ),
        collide=convert_search_result(
            partial(
                collide.search,
                max_expansions=max_expansions,
                timeout_seconds=timeout_seconds,
            ),
            MeetingResult.collide_result,
        ),
    )


def convert_search_result[TSource, TDestination](
    search: SearchFunction[TSource],
    convert: Callable[[TSource], TDestination],
) -> SearchFunction[TDestination]:
    """Apply convert to found answers while preserving unsuccessful None results.

    This binds a conversion once during assembly. Calls retain the same endpoint
    and rule signature, and search exceptions propagate unchanged.
    """

    async def converted(
        start: str, target: str, constraints: EdgeConstraints
    ) -> TDestination | None:
        """Run the selected search and interpret its answer for this deployment."""
        result = await search(start, target, constraints)
        return convert(result) if result is not None else None

    return converted
