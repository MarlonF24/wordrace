"""Check proof metadata and budget selection at the public HTTP boundary."""

from unittest.mock import patch

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from pytest import LogCaptureFixture

from search_agent.api.controller import app
from search_agent.search.contracts import (
    CollideSearchResult,
    EdgeConstraints,
    RegularSearchResult,
    SearchAlgorithms,
)


def test_api_preserves_assessments_and_loaded_snapshot_identity(
    caplog: LogCaptureFixture,
) -> None:
    """Incomplete searches remain HTTP 200 assessments and verification uses its own budget."""
    # Log purpose distinguishes two searches for the same pair with different budgets.
    caplog.set_level("INFO", logger="search_agent")
    calls: list[tuple[str, bool]] = []

    def make_searches(*, verification: bool) -> SearchAlgorithms:
        """Prepare two deterministic peers so the HTTP test needs no graph or database."""

        async def regular(
            start: str, target: str, constraints: EdgeConstraints
        ) -> RegularSearchResult:
            """Return a proof only for the separately configured verification peer."""
            calls.append(("regular", verification))
            return RegularSearchResult(
                start_path=(start, target) if verification else (),
                status="exact" if verification else "incomplete",
                stop_reason="proved" if verification else "expansion_limit",
                graph_id="loaded-snapshot",
            )

        async def collide(
            start: str, target: str, constraints: EdgeConstraints
        ) -> CollideSearchResult:
            """Keep both outgoing paths in their original directions."""
            calls.append(("collide", verification))
            return CollideSearchResult(
                start_path=(start, "pet"),
                target_path=(target, "pet"),
                status="exact" if verification else "route_found",
                graph_id="loaded-snapshot",
            )

        return SearchAlgorithms(regular, collide)

    cached: dict[str, RegularSearchResult] = {}

    async def read_cache[Result: RegularSearchResult](
        key: str, *, result_type: type[Result]
    ) -> Result | None:
        """Simulate committed cache reads using the concrete response type requested by the service."""
        value = cached.get(key)
        return result_type.model_validate(value.model_dump()) if value else None

    async def write_cache(key: str, result: RegularSearchResult) -> None:
        """Retain only proofs, matching the database cache contract."""
        if result.status in {"exact", "unreachable"}:
            cached[key] = result

    # Other tests can share this process. Count only lookups made by these requests.
    def lookups(outcome: str) -> float:
        """Read the same counter that Prometheus collects from the search process."""
        value = REGISTRY.get_sample_value(
            "wordrace_cache_lookups_total", {"outcome": outcome}
        )
        assert value is not None
        return value

    hits, misses = lookups("hit"), lookups("miss")

    # Startup owns the reported identity. The endpoint must not reread graph files later.
    with (
        patch("search_agent.api.search_service.read_result", side_effect=read_cache),
        patch("search_agent.api.search_service.write_result", side_effect=write_cache),
        patch(
            "search_agent.api.controller._build_search_algorithms",
            return_value=(
                make_searches(verification=False),
                make_searches(verification=True),
                "loaded-snapshot",
            ),
        ),
        TestClient(app) as client,
    ):
        payload: dict[str, str | dict[str, str]] = {
            "start": "DOG",
            "target": "CAT",
            "constraints": {},
        }

        # An unknown mode must not fall through to the default Regular search.
        invalid = client.post("/distance", json=payload | {"mode": "normal"})
        assert invalid.status_code == 422 and not calls

        interrupted = client.post("/search", json=payload)
        assert interrupted.status_code == 200
        assert interrupted.json()["status"] == "incomplete"
        assert interrupted.json()["start_path"] == []

        # Both endpoints accept the same proof request and retain their distinct path shapes.
        exact = client.post("/search", json=payload | {"verify": True}).json()
        assert exact["status"] == "exact" and exact["start_path"] == ["dog", "cat"]
        assert "target_path" not in exact
        # Distance and route endpoints reuse the same proof across budget choices.
        summary = client.post("/distance", json=payload).json()
        assert summary["distance"] == 1 and summary["status"] == "exact"
        assert set(summary) == {"distance", "status", "stop_reason", "graph_id"}
        assert client.post("/search", json=payload).json()["status"] == "exact"
        assert "source=cache" in caplog.text
        # A non-optimal Collide answer must not be cached, or replace a Regular proof.
        upper_bound = client.post("/collide-search", json=payload).json()
        assert upper_bound["status"] == "route_found"
        collide = client.post("/collide-search", json=payload | {"verify": True}).json()
        assert collide["target_path"] == ["cat", "pet"]
        meeting_distance = client.post(
            "/distance", json=payload | {"mode": "collide"}
        ).json()
        assert (
            meeting_distance["distance"] == 2 and meeting_distance["status"] == "exact"
        )
        assert (
            "start_path" not in meeting_distance
            and "target_path" not in meeting_distance
        )
        assert calls == [
            ("regular", False),
            ("regular", True),
            ("collide", False),
            ("collide", True),
        ]
        # A well-formed row for the wrong words must be replaced, not served
        # as this game's answer or allowed to break the distance endpoint.
        for key, result in cached.items():
            if not isinstance(result, CollideSearchResult):
                cached[key] = RegularSearchResult(
                    start_path=("dog", "bird"),
                    status="exact",
                    graph_id="loaded-snapshot",
                )
        repaired = client.post("/search", json=payload | {"verify": True}).json()
        assert repaired["start_path"] == ["dog", "cat"]
        assert client.post("/distance", json=payload).json()["distance"] == 1
        assert calls[4:] == [("regular", True)]

        # Only the four reusable answers count as hits. The wrong-word row
        # required a fifth search and the rejected mode never reached the cache.
        assert lookups("hit") - hits == 4
        assert lookups("miss") - misses == 5

        assert "purpose=hint status=incomplete reason=expansion_limit" in caplog.text
        assert "purpose=verification status=exact reason=proved" in caplog.text
        assert client.get("/search-info").json()["graph_id"] == "loaded-snapshot"
