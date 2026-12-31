"""Describe the words and rules the API accepts and what the game receives.

A hint and a saved race review need a move count. The internal route endpoints
also return the paths, using the result types in search.contracts.
"""

from pydantic import BaseModel, ConfigDict

from search_agent.db import GameMode
from search_agent.search.contracts import (
    EdgeConstraints,
    LookupWord,
    RegularSearchResult,
    SearchStatus,
)


class SearchRequest(BaseModel):
    """Ask for a route from the player's current position.

    The API lowercases both words. The caller supplies the spellings to look up.
    For example, if clicking "eats" opened "eat", send "eat" for that side.
    """

    model_config = ConfigDict(use_attribute_docstrings=True)

    verify: bool = False
    """Use the limits for saved race analysis. By default use the shorter
    limits for live hints. Some algorithms use the same limits for both."""

    start: LookupWord
    """Latest word the player reached from the start, or the start word before any moves."""
    target: LookupWord
    """Fixed destination in a regular race. In Collide, supply the current word
    on the second side. The search looks for a word both sides can reach."""
    constraints: EdgeConstraints
    """Choose which links the search can follow. The word form setting applies
    to those links and leaves the supplied start and target words unchanged."""


class DistanceRequest(SearchRequest):
    """Ask how many moves remain from the two supplied words."""

    mode: GameMode = GameMode.REGULAR
    """In Regular, reach the target. In Collide, move from both sides until the words match."""


class DistanceResponse(BaseModel):
    """How many moves search found and whether a shorter route is possible."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    distance: int | None
    """Moves across both sides, excluding the initial words. Null if search found no route."""
    status: SearchStatus
    """An exact distance is the minimum. A route_found distance may be longer.
    With no distance, unreachable rules out a route and incomplete leaves it open."""
    stop_reason: str
    """Why search stopped, even if this answer came from an earlier request."""
    graph_id: str | None
    """Version of the dictionary links used for search, or null when unknown."""

    @classmethod
    def from_result(cls, result: RegularSearchResult) -> DistanceResponse:
        """Report the move count without giving the player the solution.

        Args:
            result: A search result. Collide counts the moves made on both paths.

        Returns:
            The count, outcome, stopping reason and graph ID. A missing path gives None for the count.
        """
        return cls(
            distance=result.distance,
            status=result.status,
            stop_reason=result.stop_reason,
            graph_id=result.graph_id,
        )
