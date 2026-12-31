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
from typing import Annotated, ClassVar, Literal, NamedTuple, Self, assert_never

from pydantic import (
    AllowInfNan,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    StringConstraints,
    model_validator,
)

from search_agent.db import GameMode, SelectableLexicalKey, WinkPosTag

type LookupWord = Annotated[
    str, StringConstraints(strict=True, min_length=1, to_lower=True)
]
"""Nonempty dictionary key normalized to lowercase while preserving spaces and punctuation."""


# Cost coefficients must remain finite; resource-limit fields separately permit infinity.
type Finite[T: float] = Annotated[T, AllowInfNan(False)]
"""Require a floating-point type to reject NaN and both infinities."""


class EdgeConstraints(BaseModel, frozen=True):
    """Select the dictionary fields, parts of speech, and word form for legal links."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    lemmatized: bool = True
    """Choose where a click leads. When True, a link on "eats" leads to
    its base form (lemma) "eat". When False, it leads to "eats". The caller still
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


class LinkLookupConstraints(EdgeConstraints, frozen=True):
    """Specify which links one side of the search can follow and in which direction."""

    edge_direction: EdgeDirection
    """Direction in which this reader follows the dictionary's original links."""

    def permits_reverse_of(self, other: LinkLookupConstraints) -> bool:
        """Whether these rules allow every reversed step allowed by other.

        Args:
            other: Rules for a reader using the same dictionary and edge costs.

        Returns:
            True if the word form matches, this reader allows all the same
            sections and parts of speech, and it can follow the reverse direction.
            For example, an outgoing reader can reverse an incoming reader.
            This check compares the rules without inspecting individual links.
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
        """Choose how one side will read the links allowed by the game.

        Args:
            rules: The word form, sections and parts of speech selected for the race.
            direction: Which way to follow each permitted link.

        Returns:
            The same game rules with a direction for this reader.
        """
        # A caller can pass rules that already specify a direction. The reader
        # decides the direction for this side and keeps every other game rule.
        return cls(
            **rules.model_dump(exclude={"edge_direction"}),
            edge_direction=direction,
        )


type SearchStatus = Literal["exact", "route_found", "unreachable", "incomplete"]
"""A proved minimum, an upper bound, a proved absence, or an unfinished search."""


class RegularSearchResult(BaseModel):
    """A path to the fixed target, or an empty path if the search found none."""

    # A Regular result must reject a second path, even when it comes from cached JSON.
    model_config = ConfigDict(
        frozen=True, extra="forbid", use_attribute_docstrings=True
    )

    mode: ClassVar[GameMode] = GameMode.REGULAR
    """Use the fixed-target game's cache key for this path format."""

    status: SearchStatus = "route_found"
    """An exact path is shortest. A route_found path may have a shorter alternative.
    With no path, unreachable rules out a route and incomplete leaves the question open."""
    stop_reason: str = "unspecified"
    """Why search stopped. For example, timeout means it reached its time limit."""
    graph_id: str | None = None
    """Version of the dictionary links used for this search, or null when unknown."""

    start_path: tuple[str, ...]
    """Words visited from the start. In a regular game the last word is
    the target. In Collide it is the word where the two paths meet.
    Four words represent three moves. A single word represents zero moves."""

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        """Require a path exactly when the status reports that a route was found.

        Returns:
            This complete result after validation.

        Raises:
            ValueError: A success has no path, or a no-route outcome contains one.
        """
        has_route = self.status in {"exact", "route_found"}
        if bool(self.start_path) != has_route:
            raise ValueError("Route presence must agree with the search outcome.")
        return self

    @property
    def distance(self) -> int | None:
        """Return dictionary moves, excluding the initial word, or None without a route.

        This derived value is not serialized by the route API or persisted in
        cached route JSON. It counts moves, independently of any weighted search cost.
        """
        return len(self.start_path) - 1 if self.start_path else None


class CollideSearchResult(RegularSearchResult):
    """Two paths ending at the same word, or two empty paths if search found no meeting."""

    mode: ClassVar[GameMode] = GameMode.COLLIDE
    """Keep these two paths separate from a Regular route between the same words."""

    target_path: tuple[str, ...]
    """Words reached by following clicks from the second word.
    Both paths include their initial words and end at the same word.
    For example, two words on each path mean one move on each side, two in total."""

    @model_validator(mode="after")
    def validate_meeting(self) -> Self:
        """Require both paths to exist together and end at one shared word.

        Returns:
            This complete result after checking its two paths.

        Raises:
            ValueError: Only one path exists, or their meeting words differ.
        """
        if bool(self.start_path) != bool(self.target_path):
            raise ValueError("Collide must contain both paths or neither path.")
        if self.start_path and self.start_path[-1] != self.target_path[-1]:
            raise ValueError("Collide paths must end at the same meeting word.")
        return self

    @property
    def distance(self) -> int | None:
        """Return combined moves in both outgoing paths, or None without a meeting.

        Each path includes its initial word, so two one-word paths have distance zero.
        """
        return (
            len(self.start_path) + len(self.target_path) - 2
            if self.start_path
            else None
        )


class MeetingResult(BaseModel):
    """The paths from each starting word to the same meeting word.

    Suppose we found (dog, animal) and (cat, animal). If we looked
    backwards from cat, the second path tells us animal links to cat.
    regular_result() returns (dog, animal, cat). If we followed clicks
    from cat, collide_result() keeps both paths ending at animal.
    """

    model_config = ConfigDict(frozen=True)

    start_path: tuple[str, ...] = Field(min_length=1)
    """Words from the start root through the shared meeting."""
    target_path: tuple[str, ...] = Field(min_length=1)
    """Words from the target root through the same meeting."""
    cost: float
    """Sum of edge costs across both paths. Each dictionary move costs one unit."""

    @model_validator(mode="after")
    def validate_meeting(self) -> Self:
        """Reject internal meeting paths whose final words differ.

        Returns:
            This meeting after checking the common endpoint.

        Raises:
            ValueError: The two nonempty paths do not meet at one word.
        """
        if self.start_path[-1] != self.target_path[-1]:
            raise ValueError("Meeting paths must end at the same word.")
        return self

    def regular_result(
        self,
        *,
        status: SearchStatus = "route_found",
        stop_reason: str = "unspecified",
        graph_id: str | None = None,
    ) -> RegularSearchResult:
        """Join forward and reverse paths while constructing complete result metadata.

        Args:
            status: Route outcome supplied by the search's stopping condition; defaults to an unproved route.
            stop_reason: Reason traversal ended; defaults to unspecified for callers without proof evidence.
            graph_id: Loaded snapshot identity, or None when unavailable.

        Returns:
            A Regular result with the target path reversed and the meeting included once.
            Also supports one-way search, whose target path contains only its root.

        Raises:
            pydantic.ValidationError: status describes no route despite these meeting paths.
        """
        return RegularSearchResult(
            start_path=self.start_path + tuple(reversed(self.target_path[:-1])),
            status=status,
            stop_reason=stop_reason,
            graph_id=graph_id,
        )

    def collide_result(
        self,
        *,
        status: SearchStatus = "route_found",
        stop_reason: str = "unspecified",
        graph_id: str | None = None,
    ) -> CollideSearchResult:
        """Construct a complete Collide result without reversing either outgoing path.

        Args:
            status: Route outcome supplied by the search's stopping condition; defaults to an unproved route.
            stop_reason: Reason traversal ended; defaults to unspecified without proof evidence.
            graph_id: Loaded snapshot identity, or None when unavailable.

        Returns:
            The two paths in their original directions, with the supplied proof metadata.

        Raises:
            pydantic.ValidationError: status describes no route despite these meeting paths.
        """
        return CollideSearchResult(
            start_path=self.start_path,
            target_path=self.target_path,
            status=status,
            stop_reason=stop_reason,
            graph_id=graph_id,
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
    """How to rank paths and pick a side when both sides can move."""

    def for_mode(self, mode: GameMode) -> SearchPolicy:
        """Return the model's settings for the requested game mode."""
        match mode:
            case GameMode.REGULAR:
                return self.regular
            case GameMode.COLLIDE:
                return self.collide
        assert_never(mode)


class SearchAlgorithms(NamedTuple):
    """Keep typed search callables for each game objective."""

    regular: SearchFunction[RegularSearchResult]
    """Callable returning a start-to-target route."""
    collide: SearchFunction[CollideSearchResult]
    """Callable returning two outgoing paths to a common word."""

    def for_mode(self, mode: GameMode) -> SearchFunction[RegularSearchResult]:
        """Select the configured search for a game or benchmark case."""
        match mode:
            case GameMode.REGULAR:
                return self.regular
            case GameMode.COLLIDE:
                return self.collide
        assert_never(mode)
