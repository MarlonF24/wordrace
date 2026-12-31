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
    CollideSearchResult,
    EdgeConstraints,
    MeetingResult,
    RegularSearchResult,
    SearchAlgorithms,
    SearchFunction,
    SearchStatus,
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
    """Present a search result in the form a caller needs.

    Args:
        search: Find a route for the supplied words and rules.
        convert: Turn a successful result into the desired representation.
            For example, a regular race joins the two paths at their meeting word.

    Returns:
        A function that accepts the same inputs and converts each route it finds.
        It returns None when search finds nothing and lets errors reach the caller."""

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
    """Use one saved dictionary graph for both game modes.

    Args:
        array_graph: Links in both directions, with the rules for each click.
        max_expansions: Words whose links each search may read across both sides.
        timeout_seconds: Seconds each search can spend after preparing both sides.

    Returns:
        Two functions that report paths, why search stopped and the graph ID.
        Even when neither side finds a route the caller can tell whether search
        ran out of time or ruled out every route.
    """
    # Both functions search the same files for their entire lifetime.
    graph_id = array_graph.identity.snapshot_id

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

    async def regular_result(
        start: str, target: str, constraints: EdgeConstraints
    ) -> RegularSearchResult:
        """Find a route by following clicks from the start and tracing them back from the target.

        Args:
            start: Lowercase word from which the player can click.
            target: Fixed destination word.
            constraints: Legal-link rules shared by both search directions.

        Returns:
            One path in click order. If it is empty, the status tells the caller why.
        """
        meeting, reason = await regular.assess(
            start, target, constraints, max_expansions, timeout_seconds=timeout_seconds
        )

        # A missing route still needs a status so callers know whether to retry.
        status = _assessment_status(meeting, reason)
        if meeting is None:
            return RegularSearchResult(
                start_path=(),
                status=status,
                stop_reason=reason,
                graph_id=graph_id,
            )
        return meeting.regular_result(
            status=status, stop_reason=reason, graph_id=graph_id
        )

    async def collide_result(
        start: str, target: str, constraints: EdgeConstraints
    ) -> CollideSearchResult:
        """Find a word the player can reach by clicking from either side.

        Args:
            start: Current word on the first side.
            target: Current word on the second side.
            constraints: Legal-link rules applied to both lanes.

        Returns:
            Two paths to the same word. If both are empty, the status explains why.
        """
        meeting, reason = await collide.assess(
            start, target, constraints, max_expansions, timeout_seconds=timeout_seconds
        )

        # A missing route still needs a status so callers know whether to retry.
        status = _assessment_status(meeting, reason)
        if meeting is None:
            return CollideSearchResult(
                start_path=(),
                target_path=(),
                status=status,
                stop_reason=reason,
                graph_id=graph_id,
            )
        return meeting.collide_result(
            status=status, stop_reason=reason, graph_id=graph_id
        )

    return SearchAlgorithms(regular_result, collide_result)


def _assessment_status(meeting: MeetingResult | None, reason: str) -> SearchStatus:
    """Decide what the search established about the shortest route.

    Args:
        meeting: Best route meeting, or None when search found no route.
        reason: Why search stopped. Only proved and exhausted rule out a better route.

    Returns:
        With a route, exact or route_found. Without one, unreachable or incomplete.
    """
    proved = reason in {"proved", "exhausted"}
    if meeting is not None:
        return "exact" if proved else "route_found"
    return "unreachable" if proved else "incomplete"


def build_database_search(
    *, max_expansions: int, timeout_seconds: float
) -> SearchAlgorithms:
    """Follow clicks by reading the live dictionary in PostgreSQL.

    Args:
        max_expansions: Total words whose links each search may read.
        timeout_seconds: Seconds allowed for search after setup.

    Returns:
        Regular and Collide searches. Each opens its own database session,
        releases it on completion or cancellation and returns None if it finds no route.
    """

    async def search_meeting(
        start: str, target: str, constraints: EdgeConstraints, *, is_collide: bool
    ) -> MeetingResult | None:
        """Read links in a session that stays open until search finishes or is cancelled.

        Args:
            start: Word on the first side.
            target: Fixed destination or starting word on the other side.
            constraints: Which dictionary links can be followed.
            is_collide: Allow both sides to move toward a shared word.

        Returns:
            The best meeting found, or None if no route was found within the limits.
        """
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

    Args:
        manifest_path: JSON file describing the model files and how each
            mode uses the model's estimates to choose which words to try next.
        link_lookup: Read links from this graph or, by default, PostgreSQL.
            Both choices can still query PostgreSQL for word vectors.
        max_expansions: Total words whose links each search may read.
        timeout_seconds: Seconds to search after setup, unlimited by default.

    Returns:
        Two searches sharing one model on the CPU. Each returns a route or
        None if it found no route within its limits.

    Model loading errors reach the caller before either search is available.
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
        """Rank paths with the loaded model while the database session is open.

        Args:
            start: Word on the first side.
            target: Fixed destination or starting word on the other side.
            constraints: Which dictionary links can be followed.
            is_collide: Allow both sides to move toward a shared word.

        Returns:
            The best meeting found, or None if no route was found within the limits.
        """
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
