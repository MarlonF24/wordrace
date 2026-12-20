"""FastAPI boundary for regular and collide word-graph search."""

from __future__ import annotations

from typing import Literal, assert_never

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from search_agent.ENV import ENV
from search_agent.logger import logger
from search_agent.search import (
    AStarScorer,
    CollideSearchResult,
    EdgeConstraints,
    GeneralizedShortestPathSearch,
    IgraphSearch,
    LearnedCostHeuristic,
    RegularSearchResult,
    SearchAlgorithm,
)


def _build_search_algorithm() -> SearchAlgorithm:
    """Construct the configured route search implementation."""
    # Construct only the selected algorithm and pass prepared objects to its scorer.
    match ENV.search_algorithm:
        case "igraph":
            return IgraphSearch()
        case "learned":
            import torch

            from search_agent.search.deep_learn.serving.predictor import (
                SavedWordPredictor,
            )

            predictor = SavedWordPredictor.load(
                ENV.search_model_path, torch.device("cpu")
            )
            return GeneralizedShortestPathSearch.best_first_search(
                scorer=AStarScorer(heuristic=LearnedCostHeuristic(predictor)),
            )
        case _:
            assert_never(ENV.search_algorithm)


search_algorithm = _build_search_algorithm()

app = FastAPI()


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
        start: Initial word for the first lane. Search implementations lowercase it
            but do not derive its lemma; the game resolves that before requesting.
        target: Destination in regular mode, or initial word of the second lane in
            collide mode. It is not necessarily the meeting word in collide mode.
        constraints: Which displayed/base-form links, dictionary sections, and token
            parts of speech may be followed. See `EdgeConstraints` for their meaning.
    """

    start: str
    target: str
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
    result = await search_algorithm.search_regular(
        request.start,
        request.target,
        edge_constraints=request.constraints,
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
    result = await search_algorithm.search_collide(
        request.start,
        request.target,
        edge_constraints=request.constraints,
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
