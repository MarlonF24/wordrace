"""Check shared measurements retain failures and respect reference scope."""

import asyncio
import math
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from search_agent.db import GameMode
from search_agent.search.benchmark import (
    BenchmarkCase,
    BenchmarkReference,
    measure_query,
    write_benchmark_outputs,
)
from search_agent.search.contracts import EdgeConstraints, RegularSearchResult


def test_measurement_distinguishes_success_failure_and_reference_scope(
    tmp_path: Path,
) -> None:
    """A live-coverage result is not compared as an exact snapshot result."""
    case = BenchmarkCase(
        identifier="case",
        start="a",
        target="b",
        mode=GameMode.REGULAR,
        constraints=EdgeConstraints(),
        reference=BenchmarkReference(status="reachable", cost=1),
    )

    async def success(query: BenchmarkCase) -> RegularSearchResult:
        return RegularSearchResult(start_path=(query.start, query.target))

    async def fail(query: BenchmarkCase) -> None:
        raise RuntimeError("test provider failure")

    async def check() -> None:
        """Record found routes, incomparable references, and provider failures in one report."""
        found = await measure_query(case, success, algorithm="array")
        assert found.success and found.extra_cost == 0
        broader = await measure_query(
            case, success, algorithm="database", reference_comparable=False
        )
        assert (
            broader.success
            and broader.reference_status == "incomparable"
            and broader.extra_cost is None
        )
        failed = await measure_query(case, fail, algorithm="broken")
        assert failed.status == "error" and "test provider failure" in (
            failed.error or ""
        )
        write_benchmark_outputs([found, broader, failed], tmp_path)
        # Reports must store the same mode a caller supplies in a case file.
        queries = pl.read_parquet(tmp_path / "queries.parquet")
        summary = pl.read_csv(tmp_path / "summary.csv")
        assert queries["mode"].to_list() == ["regular"] * 3
        assert set(summary["mode"]) == {"regular"}

    asyncio.run(check())


def test_invalid_reference_and_coefficient_values_fail_before_execution() -> None:
    """Validated metadata cannot mislabel unavailable costs or accept nonfinite costs."""
    with pytest.raises(ValidationError):
        BenchmarkReference(status="reachable")
    with pytest.raises(ValidationError):
        BenchmarkReference(status="reachable", cost=math.inf)


def test_configured_array_and_exact_backend_share_frozen_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public runner resolves awaited references before comparing selected backends."""
    import json

    from search_agent import environment
    from search_agent.search.benchmark import (
        BenchmarkPreset,
        BenchmarkSettings,
        run_configured_benchmark,
    )
    from search_agent.tests.test_graph_storage import graph_fixture

    graph_dir, _ = graph_fixture(tmp_path / "graph")
    monkeypatch.setattr(
        environment,
        "ENV",
        environment.ENV.model_copy(update={"search_graph_dir": graph_dir}),
    )
    # Both modes can reach b in one move. In Collide the second side stays at b.
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "identifier": mode,
                    "mode": mode,
                    "start": "a",
                    "target": "b",
                    "constraints": {},
                }
                for mode in ("regular", "collide")
            ]
        )
    )

    settings = BenchmarkSettings(
        cases=cases,
        output=tmp_path / "results",
        algorithms=(BenchmarkPreset.ARRAY, BenchmarkPreset.IGRAPH),
    )
    measurements = asyncio.run(run_configured_benchmark(settings))
    assert len(measurements) == 4
    assert {row.case.mode for row in measurements} == set(GameMode)
    assert all(
        row.success and row.extra_cost == 0 and row.legal for row in measurements
    )


def test_empty_assessment_has_no_distance_instead_of_a_negative_length() -> None:
    """A bounded empty assessment is a failed attempt, not a malformed negative-cost route."""
    case = BenchmarkCase(
        identifier="limited",
        start="a",
        target="b",
        mode=GameMode.REGULAR,
        constraints=EdgeConstraints(),
    )

    async def limited(query: BenchmarkCase) -> RegularSearchResult:
        """Return a well-formed response from an algorithm stopped before finding a route."""
        del query
        return RegularSearchResult(
            start_path=(), status="incomplete", stop_reason="expansion_limit"
        )

    result = asyncio.run(measure_query(case, limited, algorithm="bounded"))
    assert result.status == "no_route"
    assert result.length is None and result.cost is None


def test_weighted_meeting_cost_is_distinct_from_its_move_count() -> None:
    """Result distance centralization must not replace a custom operation's weighted cost."""
    from search_agent.search.contracts import MeetingResult

    case = BenchmarkCase(
        identifier="weighted",
        start="a",
        target="b",
        mode=GameMode.REGULAR,
        constraints=EdgeConstraints(),
    )

    async def weighted(query: BenchmarkCase) -> MeetingResult:
        """Return a two-move route whose edge weights sum to five."""
        del query
        return MeetingResult(
            start_path=("a", "meeting"), target_path=("b", "meeting"), cost=5
        )

    measured = asyncio.run(measure_query(case, weighted, algorithm="weighted"))
    assert measured.success
    assert measured.length == 2 and measured.cost == 5
