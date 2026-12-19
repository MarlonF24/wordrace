"""Search rules and results shared by the API and route-search implementations.

A graph link represents a word that can be clicked in a dictionary field.
Regular search follows links from the start to the target. Collide search
follows links outward from both endpoints until the two paths reach one word.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict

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
    """Words visited from start to target, including both endpoints.

    Each adjacent pair represents one move. A path with four words therefore
    contains three moves; a one-word path requires no moves.
    """

    start_path: tuple[str, ...]


class CollideSearchResult(RegularSearchResult):
    """Paths from each endpoint to a shared word, with both initial words included.

    Both paths follow outgoing links. The target path is ordered from the
    original target toward the meeting word, not in reverse.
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
        """Follow allowed links from start to target; return None if none is found."""
        ...

    async def search_collide(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints = EdgeConstraints(),
    ) -> CollideSearchResult | None:
        """Follow links from both endpoints; return their meeting paths or None."""
        ...
