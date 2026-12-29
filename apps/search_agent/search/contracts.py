"""Search rules and results shared by the API and route-search implementations.

A graph link represents a word that can be clicked in a dictionary field.
Regular search follows links from the start to the target. Collide search
follows links outward from both endpoints until the two paths reach one word.

When the API or a public search function validates a LookupWord, it requires
a nonempty string and converts it to lowercase. For example, "Ice Cream"
becomes "ice cream". Spaces and punctuation stay in place. Validation does
not check whether a word exists in the dictionary or convert it to its
dictionary form (lemma). Internal lookups reuse the validated spellings.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Annotated, Literal, NamedTuple

from pydantic import (
    AllowInfNan,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    StringConstraints,
)

from search_agent.db import SelectableLexicalKey, WinkPosTag

type LookupWord = Annotated[
    str, StringConstraints(strict=True, min_length=1, to_lower=True)
]
"""Nonempty dictionary key normalized to lowercase while preserving spaces and punctuation."""


# Cost coefficients must remain finite; resource-limit fields separately permit infinity.
type Finite[T: float] = Annotated[T, AllowInfNan(False)]
"""Require a floating-point type to reject NaN and both infinities."""


class EdgeConstraints(BaseModel):
    """Select the dictionary fields, parts of speech, and word form for legal links."""

    model_config = ConfigDict(frozen=True)

    lemmatized: bool = True
    """Choose where a click leads. When True, a link on "eats" leads to
    its lemma "eat". When False, it leads to "eats". The caller still
    supplies the exact start and target words to look up."""
    available_lexical_fields: frozenset[SelectableLexicalKey] = frozenset(
        SelectableLexicalKey
    )
    """Dictionary fields from which links may be followed, such as synonyms."""
    available_pos: frozenset[WinkPosTag] = frozenset(WinkPosTag)
    """Parts of speech a clickable word may have in its sentence. For example,
    a verb in a noun's definition needs the VERB tag to be allowed."""

    @property
    def link_field(self) -> str:
        """Select the stored lemma or displayed-word branch of all_links."""
        return "lemma" if self.lemmatized else "word"


# Reuse the immutable default when callers leave legal-link rules unspecified.
DEFAULT_EDGE_CONSTRAINTS = EdgeConstraints()
"""By default, follow links to lemmas in every section and allow all parts of speech."""


class EdgeDirection(StrEnum):
    """Choose which links to read from a word.

    If A links to B, outgoing can step from A to B and incoming can step
    from B to A. Bidirectional permits either step. This choice applies
    to one side of the search. A regular search can explore both sides
    while using outgoing on one side and incoming on the other.

    Learned models use these values in declaration order as input columns.
    """

    OUTGOING = "outgoing"
    """Follow original links from their source word to their destination word."""
    INCOMING = "incoming"
    """Follow original links backward, from their destination to their source."""
    BIDIRECTIONAL = "bidirectional"
    """Allow each original link to be followed in either direction."""

    @property
    def reversed(self) -> EdgeDirection:
        """Return the direction used to walk the same links backward."""
        return {
            EdgeDirection.OUTGOING: EdgeDirection.INCOMING,
            EdgeDirection.INCOMING: EdgeDirection.OUTGOING,
            EdgeDirection.BIDIRECTIONAL: EdgeDirection.BIDIRECTIONAL,
        }[self]


class LinkLookupConstraints(EdgeConstraints):
    """Specify which links one side of the search can follow and in which direction."""

    edge_direction: EdgeDirection
    """Direction in which this reader follows the dictionary's original links."""

    def permits_reverse_of(self, other: LinkLookupConstraints) -> bool:
        """Whether these rules allow every reversed step allowed by other.

        Both readers must use the same dictionary graph and edge costs. The word
        form must match, and these field and POS sets must contain the other's.
        For example, outgoing can reverse incoming, while bidirectional can
        reverse any direction. This checks what the rules guarantee; it does
        not scan the graph for additional inclusions that happen to hold.
        """
        return (
            self.lemmatized == other.lemmatized
            and self.available_lexical_fields >= other.available_lexical_fields
            and self.available_pos >= other.available_pos
            and (
                self.edge_direction is EdgeDirection.BIDIRECTIONAL
                or self.edge_direction is other.edge_direction.reversed
            )
        )

    @classmethod
    def from_rules(
        cls, rules: EdgeConstraints, direction: EdgeDirection
    ) -> LinkLookupConstraints:
        """Retain the game rules and select the provider's configured direction."""
        return cls(
            lemmatized=rules.lemmatized,
            available_lexical_fields=rules.available_lexical_fields,
            available_pos=rules.available_pos,
            edge_direction=direction,
        )


class RegularSearchResult(BaseModel):
    """Store the words visited from start to target, including both endpoints."""

    start_path: tuple[str, ...]
    """Words visited from the start. In a regular game the last word is
    the target. In Collide it is the word where the two paths meet.
    Four words represent three moves. A single word represents zero moves."""


class CollideSearchResult(RegularSearchResult):
    """Store outgoing paths from both endpoints to one shared meeting word."""

    target_path: tuple[str, ...]
    """Target-to-meeting route in forward traversal order, not reversed.
    Both paths include their initial words and end at the same word. Combined
    move count is len(start_path) + len(target_path) - 2."""


class MeetingResult(BaseModel):
    """The paths from each starting word to the same meeting word.

    Suppose we found (dog, animal) and (cat, animal). If we looked
    backwards from cat, the second path tells us animal links to cat.
    regular_result() returns (dog, animal, cat). If we followed clicks
    from cat, collide_result() keeps both paths ending at animal.
    """

    start_path: tuple[str, ...]
    """Words from the start root through the shared meeting."""
    target_path: tuple[str, ...]
    """Words from the target root through the same meeting."""
    cost: float
    """Sum of edge costs across both paths. Each dictionary move costs one unit."""

    def regular_result(self) -> RegularSearchResult:
        """Reverse the path from the target and include the meeting word only once.

        Also applies to one-way search, whose target path contains just its root.
        """
        return RegularSearchResult(
            start_path=self.start_path + tuple(reversed(self.target_path[:-1]))
        )

    def collide_result(self) -> CollideSearchResult:
        """Keep both paths when both readers follow outgoing edges in the game graph."""
        return CollideSearchResult(
            start_path=self.start_path, target_path=self.target_path
        )


# Callers pass normalized endpoints and rules positionally. Implementations may
# expose additional optional limits. A bound method or async callable both fit.
type SearchFunction[Result] = Callable[
    [str, str, EdgeConstraints], Awaitable[Result | None]
]
"""Asynchronous search callable accepting endpoints and rules and returning paths or None."""


class SearchPolicy(BaseModel):
    """Choose how to rank words waiting to be explored by learned search."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    ordering: Literal["astar", "greedy", "uniform_cost"] = "astar"
    """A-star includes moves already spent. Greedy ordering uses the
    remaining-cost estimate alone. Uniform-cost ordering uses accumulated cost."""
    heuristic_weight: PositiveFloat = 1.0
    """Multiplier of predicted remaining cost in A-star ordering.
    Uniform-cost ordering uses accumulated cost without calling the model."""
    unreachable_penalty: NonNegativeFloat = 0.0
    """Additional cost units times predicted unreachability.
    It changes ordering and never removes a legal candidate."""


class CollideSearchPolicy(SearchPolicy):
    """Choose which side moves next while looking for a shared word."""

    alternate_lanes: bool = False
    """Alternate nonempty lanes when true. Otherwise expand
    the lane whose best queued path has the lower queue score."""


class SearchPolicies(BaseModel):
    """Choose how to explore paths in each game mode using one shared model."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    regular: SearchPolicy = Field(default_factory=SearchPolicy)
    """Queue ordering for a fixed destination."""
    collide: CollideSearchPolicy = Field(default_factory=CollideSearchPolicy)
    """Queue ordering and lane selection for finding a common descendant."""


class SearchAlgorithms(NamedTuple):
    """Keep typed search callables for each game objective."""

    regular: SearchFunction[RegularSearchResult]
    """Callable returning a start-to-target route."""
    collide: SearchFunction[CollideSearchResult]
    """Callable returning two outgoing paths to a common word."""
