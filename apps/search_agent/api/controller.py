"""FastAPI boundary for regular and collide searches over dictionary words."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal, assert_never

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from search_agent.environment import ENV
from search_agent.logger import logger
from search_agent.search import (
    CollideSearchResult,
    EdgeConstraints,
    RegularSearchResult,
    SearchAlgorithms,
)
from search_agent.search.contracts import LookupWord
from search_agent.search.igraph_search.search import IgraphSearch


def _build_search_algorithm() -> SearchAlgorithms:
    """Construct the configured route search implementation."""
    # Construct only the selected algorithm and pass prepared objects to its scorer.
    match ENV.search_algorithm:
        case "uniform_cost":
            from search_agent.search.assembly import build_array_search
            from search_agent.search.generalised_search.link_lookup.array_lookup import (
                ArrayGraph,
            )

            # Load one shared snapshot. Rules filter its relation labels per request.
            array_graph = ArrayGraph.load(
                ENV.search_graph_dir / "nodes.parquet", ENV.search_graph_dir / "tagged"
            )
            return build_array_search(
                array_graph,
                max_expansions=ENV.search_max_expansions,
                timeout_seconds=ENV.search_timeout_seconds,
            )

        case "igraph":
            algorithm = IgraphSearch()
            return SearchAlgorithms(algorithm.search_regular, algorithm.search_collide)

        case "learned":
            import torch

            from search_agent.search.generalised_search.scoring.heuristic.learned.serving.predictor import (
                LearnedCostPredictor,
            )

            cost_predictor = LearnedCostPredictor.load(
                ENV.search_model_path, torch.device("cpu")
            )
            from search_agent.search.assembly import build_learned_search
            from search_agent.search.generalised_search.scoring.heuristic.learned.serving.config import (
                ServingManifest,
            )

            return build_learned_search(
                cost_predictor,
                ServingManifest.model_validate_json(
                    ENV.search_model_path.read_text()
                ).search,
                max_expansions=ENV.search_max_expansions,
                timeout_seconds=ENV.search_timeout_seconds,
            )

        case _:
            assert_never(ENV.search_algorithm)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
    """Prepare the selected backend when serving starts, rather than at import."""
    application.state.search_algorithm = _build_search_algorithm()
    yield


app = FastAPI(lifespan=lifespan)


class HealthResponse(BaseModel):
    """Indicate that the HTTP process can answer a health request.

    Attributes:
        status: Fixed "ok" value. It does not certify PostgreSQL access, graph files,
            model availability, or that a route search would succeed.
    """

    status: Literal["ok"] = "ok"


class SearchRequest(BaseModel):
    """Request a route using persisted game endpoints and legal-link rules.

    Attributes:
        start: Initial word for the first lane. LookupWord converts it to lowercase.
            The game resolves its base form before requesting when needed.
        target: Destination in regular mode, or initial word of the second lane in
            collide mode. LookupWord converts it to lowercase. It is not necessarily
            the meeting word in collide mode.
        constraints: Which displayed/base-form links, dictionary sections, and token
            parts of speech may be followed. See `EdgeConstraints` for their meaning.
    """

    start: LookupWord
    target: LookupWord
    constraints: EdgeConstraints


@app.get("/health", include_in_schema=False)
def health() -> HealthResponse:
    """Report HTTP process status without loading graphs or checking the database."""
    return HealthResponse()


@app.post(
    "/search",
    operation_id="search_regular",
    response_model=RegularSearchResult,
    responses={404: {"description": "No legal regular route was found."}},
)
async def search(request: SearchRequest) -> RegularSearchResult:
    """Find a route that follows the request's game constraints.

    Args:
        request: Start and target words, allowed dictionary sections, and
            allowed parts of speech.

    Returns:
        The ordered words from the start through the target.

    Raises:
        HTTPException: Status 404 when the configured search finds no route.
    """
    algorithms: SearchAlgorithms = app.state.search_algorithm
    result = await algorithms.regular(
        request.start,
        request.target,
        request.constraints,
    )
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"No route found from '{request.start}' to '{request.target}'.",
        )

    logger.info(
        "Regular search completed: %s -> %s (%s).",
        request.start,
        request.target,
        result.start_path,
    )
    return result


@app.post(
    "/collide-search",
    operation_id="search_collide",
    response_model=CollideSearchResult,
    responses={404: {"description": "No legal collide route was found."}},
)
async def collide_search(request: SearchRequest) -> CollideSearchResult:
    """Find two legal routes that meet at the same word.

    Args:
        request: Both endpoint words, plus the dictionary sections and parts of
            speech allowed for both sides.

    Returns:
        The ordered words for the start and target lanes, ending at their
        shared meeting word.

    Raises:
        HTTPException: Status 404 when the configured search finds no meeting paths.
    """
    algorithms: SearchAlgorithms = app.state.search_algorithm
    result = await algorithms.collide(
        request.start,
        request.target,
        request.constraints,
    )
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No collision route found from '{request.start}' and '{request.target}'."
            ),
        )

    logger.info(
        "Collide search completed: %s and %s (%s, %s).",
        request.start,
        request.target,
        result.start_path,
        result.target_path,
    )
    return result
