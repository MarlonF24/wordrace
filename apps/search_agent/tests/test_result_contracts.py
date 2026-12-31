"""Protect result invariants and move counts before results reach HTTP or cache storage."""

import pytest
from pydantic import ValidationError

from search_agent.search.contracts import (
    CollideSearchResult,
    MeetingResult,
    RegularSearchResult,
)


def test_distances_belong_to_result_types_without_changing_serialization() -> None:
    """Counts exclude each initial word and preserve zero as distinct from no result."""
    regular = RegularSearchResult(start_path=("dog", "pet", "cat"), status="exact")
    collide = CollideSearchResult(
        start_path=("dog", "animal", "life"), target_path=("plant", "life")
    )
    assert regular.distance == 2
    assert collide.distance == 3
    assert RegularSearchResult(start_path=("dog",)).distance == 0
    assert CollideSearchResult(start_path=("dog",), target_path=("dog",)).distance == 0
    assert RegularSearchResult(start_path=(), status="incomplete").distance is None
    assert (
        CollideSearchResult(
            start_path=(), target_path=(), status="unreachable"
        ).distance
        is None
    )
    assert (
        "distance" not in regular.model_dump()
        and "distance" not in collide.model_dump()
    )


def test_regular_cache_entry_cannot_hide_a_second_path() -> None:
    """A misplaced Collide result must never certify a Regular route."""
    # The first side reaches pet in one move, but pet was the meeting word.
    payload = CollideSearchResult(
        start_path=("dog", "pet"), target_path=("cat", "pet"), status="exact"
    ).model_dump(mode="json")
    with pytest.raises(ValidationError, match="target_path"):
        RegularSearchResult.model_validate(payload)


def test_route_presence_must_match_the_outcome() -> None:
    """Reject both contradictions: a successful empty result and a no-route result carrying a path."""
    with pytest.raises(ValidationError):
        RegularSearchResult(start_path=(), status="exact")
    with pytest.raises(ValidationError):
        RegularSearchResult(start_path=("dog",), status="unreachable")


def test_collide_and_meeting_paths_must_agree_on_the_meeting_word() -> None:
    """Matching path roots is insufficient when the two endpoints never meet."""
    with pytest.raises(ValidationError):
        CollideSearchResult(start_path=("dog", "pet"), target_path=("cat", "animal"))
    with pytest.raises(ValidationError):
        CollideSearchResult(start_path=("dog",), target_path=())
    with pytest.raises(ValidationError):
        MeetingResult(start_path=("dog", "pet"), target_path=("cat", "animal"), cost=2)


def test_complete_results_are_immutable() -> None:
    """Changing metadata after validation must not create a contradictory cached result."""
    result = RegularSearchResult(start_path=("dog",), status="exact")
    with pytest.raises(ValidationError):
        result.status = "unreachable"
