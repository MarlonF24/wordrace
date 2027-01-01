"""Find routes for internal callers and report move counts to the game.

At startup the API loads the algorithm selected by SEARCH_ALGORITHM. Requests
supply two words and the rules that decide which dictionary links are legal.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal, assert_never

from fastapi import FastAPI
from prometheus_client import start_http_server
from pydantic import BaseModel, ConfigDict

from search_agent.api.models import DistanceRequest, DistanceResponse, SearchRequest
from search_agent.api.search_service import SearchService
from search_agent.db import GameMode
from search_agent.db.search.result_cache import close_cache
from search_agent.environment import ENV
from search_agent.logger import logger
from search_agent.search import (
    CollideSearchResult,
    RegularSearchResult,
    SearchAlgorithms,
)


def _build_search_algorithms() -> tuple[SearchAlgorithms, SearchAlgorithms, str | None]:
    """Load the configured search algorithm once for the lifetime of this process.

    Returns:
        Searches for live hints, searches for saved reviews and the ID of the
        dictionary graph. Only uniform cost search supplies this ID and can use
        different time and expansion limits for reviews. The other algorithms
        use the same search for both purposes and return None for the ID.

    If the graph or model fails to load, the API cannot start.
    """
    # Load the files and libraries for the chosen algorithm only.
    match ENV.search_algorithm:
        case "uniform_cost":
            from search_agent.search.assembly import build_array_search
            from search_agent.search.generalised_search.link_lookup.array_lookup import (
                ArrayGraph,
            )

            # Every request uses the same dictionary links and chooses which to allow.
            array_graph = ArrayGraph.load_compact(ENV.search_graph_dir)

            # Reviews can spend longer searching than a player waiting for a hint.
            return (
                build_array_search(
                    array_graph,
                    max_expansions=ENV.search_max_expansions,
                    timeout_seconds=ENV.search_timeout_seconds,
                ),
                build_array_search(
                    array_graph,
                    max_expansions=ENV.verification_max_expansions,
                    timeout_seconds=ENV.verification_timeout_seconds,
                ),
                array_graph.identity.snapshot_id,
            )

        case "igraph":
            from search_agent.search.igraph_search.search import IgraphSearch

            algorithm = IgraphSearch()
            searches = SearchAlgorithms(
                algorithm.search_regular, algorithm.search_collide
            )
            return searches, searches, None

        case "learned":
            from search_agent.search.assembly import build_learned_search

            searches = build_learned_search(
                ENV.search_model_path,
                max_expansions=ENV.search_max_expansions,
                timeout_seconds=ENV.search_timeout_seconds,
            )
            return searches, searches, None

        case _:
            assert_never(ENV.search_algorithm)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
    """Prepare the typed search service at startup and close cache connections at shutdown.

    Args:
        application: FastAPI instance whose state retains the service and loaded graph identity.

    Yields:
        Control to FastAPI after startup has finished. Loader errors propagate;
        the finally block releases cache connections when serving ends.
    """
    # Share the loaded graph across requests until the API shuts down.
    interactive, verification, graph_id = _build_search_algorithms()
    application.state.search_service = SearchService(
        interactive, verification, graph_id
    )

    # Keep counters off the API port. Only a running API should answer a scrape.
    metrics = None
    if ENV.metrics_port:
        try:
            metrics, _ = start_http_server(ENV.metrics_port, addr=ENV.api_host)
        except OSError:
            # A port conflict should leave the search API available to players.
            logger.exception(
                "Could not serve search metrics on port %s", ENV.metrics_port
            )

    try:
        yield
    finally:
        # Release the port before another API instance starts in this process.
        if metrics:
            metrics.shutdown()
            metrics.server_close()
        await close_cache()


app = FastAPI(lifespan=lifespan)
"""HTTP application that prepares the selected search algorithm during startup."""


class HealthResponse(BaseModel):
    """Indicate that the HTTP process can answer a health request."""

    status: Literal["ok"] = "ok"
    """Fixed "ok" value. It does not certify PostgreSQL access, graph files,
    model availability, or that a route search would succeed."""


@app.get("/health", include_in_schema=False)
def health() -> HealthResponse:
    """Report HTTP process status without loading graphs or checking the database."""
    return HealthResponse()


@app.post(
    "/search",
    operation_id="search_regular",
    response_model=RegularSearchResult,
)
async def search(request: SearchRequest) -> RegularSearchResult:
    """Find a route that follows the request's game constraints.

    Args:
        request: Start and target words, allowed dictionary sections, and
            allowed parts of speech.

    Returns:
        The path starts at the supplied start word and ends at the target.
        An empty path with status unreachable means no legal route exists.
        With status incomplete, search stopped before it could decide.
    """
    service: SearchService = app.state.search_service
    return await service.regular(request)


@app.post(
    "/collide-search",
    operation_id="search_collide",
    response_model=CollideSearchResult,
)
async def collide_search(request: SearchRequest) -> CollideSearchResult:
    """Find two legal routes that meet at the same word.

    Args:
        request: Both endpoint words, plus the dictionary sections and parts of
            speech allowed for both sides.

    Returns:
        The ordered words for the start and target lanes, ending at their
        shared meeting word.

    If both paths are empty, check the status. With unreachable the sides
    cannot meet. With incomplete the search stopped before it could decide.
    """
    service: SearchService = app.state.search_service
    return await service.collide(request)


@app.post("/distance", operation_id="search_distance", response_model=DistanceResponse)
async def distance(request: DistanceRequest) -> DistanceResponse:
    """Count the moves remaining without revealing a route.

    Args:
        request: Current words, race mode, allowed links and whether to use the
            search limits for saved reviews.

    Returns:
        A count for the whole race position, including both sides in Collide.
        Check status to tell whether the count is a minimum and, if the count
        is missing, whether search ruled out a route.
    """
    service: SearchService = app.state.search_service
    # Each mode counts moves on different paths. Keep the public response identical.
    match request.mode:
        case GameMode.REGULAR:
            result = await service.regular(request)
        case GameMode.COLLIDE:
            result = await service.collide(request)
        case _:
            assert_never(request.mode)
    return DistanceResponse.from_result(result)


class SearchInfoResponse(BaseModel):
    """Identify the graph whose results this process can certify."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    algorithm: str
    """The search algorithm selected when the API started."""
    graph_id: str | None
    """ID of the dictionary links in memory. Null if the algorithm cannot identify them."""


@app.get("/search-info", response_model=SearchInfoResponse)
def search_info() -> SearchInfoResponse:
    """Identify the dictionary version that a new search would use."""
    # Report the graph loaded at startup, even if an operator later replaces its files.
    service: SearchService = app.state.search_service
    return SearchInfoResponse(algorithm=ENV.search_algorithm, graph_id=service.graph_id)
