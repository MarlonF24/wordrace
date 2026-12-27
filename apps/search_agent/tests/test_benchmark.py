"""Check shared measurements retain failures and respect reference scope."""

import asyncio
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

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
        mode="regular",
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
        assert (tmp_path / "queries.parquet").is_file() and (
            tmp_path / "summary.csv"
        ).is_file()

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
        BenchmarkSettings,
        ConfiguredAlgorithm,
        run_configured_benchmark,
    )
    from search_agent.tests.test_graph_storage import graph_fixture

    graph_dir, _ = graph_fixture(tmp_path / "graph")
    monkeypatch.setattr(
        environment,
        "ENV",
        environment.ENV.model_copy(update={"search_graph_dir": graph_dir}),
    )
    case = BenchmarkCase(
        identifier="edge",
        start="a",
        target="b",
        mode="regular",
        constraints=EdgeConstraints(),
    )
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([case.model_dump(mode="json")]))
    settings = BenchmarkSettings(
        cases=cases,
        output=tmp_path / "results",
        algorithms=(ConfiguredAlgorithm.ARRAY, ConfiguredAlgorithm.IGRAPH),
    )
    measurements = asyncio.run(run_configured_benchmark(settings))
    assert len(measurements) == 2
    assert all(
        row.success and row.extra_cost == 0 and row.legal for row in measurements
    )
