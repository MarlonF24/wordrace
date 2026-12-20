"""Search rules and results shared by the API and route-search implementations.

A graph link represents a word that can be clicked in a dictionary field.
Regular search follows links from the start to the target. Collide search
follows links outward from both endpoints until the two paths reach one word.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from search_agent.db import SelectableLexicalKey, WinkPosTag


class EdgeConstraints(BaseModel):
    """Select which dictionary links a search may follow.

    Attributes:
        lemmatized: Use each clicked word's base form, such as "eat" for "eats",
            instead of its displayed form. This does not convert the endpoints.
        available_lexical_fields: Fields to read links from, such as definitions,
            synonyms, or examples.
        available_pos: Allowed parts of speech of the clicked word in its source
            text. These are Wink NLP tags, not the destination entry's POS.
    """

    model_config = ConfigDict(frozen=True)

    lemmatized: bool = True
    available_lexical_fields: frozenset[SelectableLexicalKey] = frozenset(
        SelectableLexicalKey
    )
    available_pos: frozenset[WinkPosTag] = frozenset(WinkPosTag)

    @property
    def link_field(self) -> str:
        """Select the stored base-form links (l) or displayed-word links (w)."""
        return "l" if self.lemmatized else "w"


class RegularSearchResult(BaseModel):
    """Store the words visited from start to target, including both endpoints.

    Attributes:
        start_path: Ordered route beginning at the requested start and ending at
            the requested target. Each adjacent pair is one move: four words mean
            three moves. A one-word route requires no moves.
    """

    start_path: tuple[str, ...]


class CollideSearchResult(RegularSearchResult):
    """Store outgoing paths from both endpoints to one shared meeting word.

    Attributes:
        start_path: Start-to-meeting route inherited from RegularSearchResult.
        target_path: Target-to-meeting route in forward traversal order, not reversed.
            Both paths include their initial words and end at the same word. Combined
            move count is len(start_path) + len(target_path) - 2.
    """

    target_path: tuple[str, ...]


class SearchAlgorithm(Protocol):
    """Find routes using the same game rules across search implementations.

    Implementations may impose search limits. A None result means no route was
    found; it does not always prove that no route exists.
    """

    async def search_regular(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints = EdgeConstraints(),
    ) -> RegularSearchResult | None:
        """Find a directed route from the start word to the requested target.

        Args:
            start: Initial word; the implementation determines normalization details.
            target: Destination word.
            edge_constraints: Legal dictionary sections, token POS tags, and raw/lemma
                link representation; see EdgeConstraints.

        Returns:
            A RegularSearchResult or None when no route is found. Implementations with
            resource limits may return None without proving the target is unreachable.
        """
        ...

    async def search_collide(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints = EdgeConstraints(),
    ) -> CollideSearchResult | None:
        """Follow outgoing links from both endpoints until a shared word is found.

        Args:
            start: Initial word of the first lane.
            target: Initial word of the second lane, not a fixed destination for the
                first.
            edge_constraints: Legal-link rules applied to both lanes.

        Returns:
            A CollideSearchResult whose two paths end together, or None when no meeting
            is found. Resource-limited implementations need not prove unreachability.
        """
        ...


class SearchPolicy(BaseModel):
    """Select search ordering without selecting or replacing the fitted model.

    Attributes:
        ordering: A-star includes moves already spent. Greedy ordering uses the
            remaining-cost estimate alone.
        heuristic_weight: Multiplier of predicted remaining moves in A-star ordering.
            Zero uses uniform-cost search and avoids unnecessary model calls.
        unreachable_penalty: Additional move units times predicted unreachability.
            It changes ordering and never removes a legal candidate.
        balance_collide_lanes: Alternate nonempty Collide lanes independently of score scale.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    ordering: Literal["astar", "greedy"] = "astar"
    heuristic_weight: float = Field(default=1, ge=0)
    unreachable_penalty: float = Field(default=0, ge=0)
    balance_collide_lanes: bool = False


class SearchPolicies(BaseModel):
    """Use objective-specific ordering with the same configured prediction model.

    Attributes:
        regular: Priorities for a fixed destination.
        collide: Priorities and lane balance for finding a common outgoing descendant.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    regular: SearchPolicy = Field(default_factory=SearchPolicy)
    collide: SearchPolicy = Field(default_factory=SearchPolicy)
