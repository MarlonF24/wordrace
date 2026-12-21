"""FastAPI boundary for regular and collide word-graph search."""

from __future__ import annotations

from typing import Literal, assert_never

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from search_agent.ENV import ENV
from search_agent.logger import logger
from search_agent.search import (
    CollideSearchResult,
    EdgeConstraints,
    IgraphSearch,
    RegularSearchResult,
    SearchAlgorithms,
)
from search_agent.search.contracts import LookupWord


def _build_search_algorithm() -> SearchAlgorithms:
    """Construct the configured route search implementation."""
    # Construct only the selected algorithm and pass prepared objects to its scorer.
    match ENV.search_algorithm:
        case "uniform_cost":
            from search_agent.search.array_graph import ArrayGraph
            from search_agent.search.assembly import build_array_search

            # Load one shared snapshot. Rules filter its relation labels per request.
            graph = ArrayGraph.load(
                ENV.search_graph_dir / "nodes.parquet", ENV.search_graph_dir / "tagged"
            )
            return build_array_search(
                graph,
                max_expansions=ENV.search_max_expansions,
                timeout_seconds=ENV.search_timeout_seconds,
            )
        case "igraph":
            algorithm = IgraphSearch()
            return SearchAlgorithms(algorithm.search_regular, algorithm.search_collide)
        case "learned":
            import torch

            from search_agent.search.deep_learn.serving.predictor import (
                LearnedCostPredictor,
            )

            predictor = LearnedCostPredictor.load(
                ENV.search_model_path, torch.device("cpu")
            )
            from search_agent.search.deep_learn.serving.config import ServingManifest
            from search_agent.search.learned_search import build_learned_search

            return build_learned_search(
                predictor,
                ServingManifest.model_validate_json(
                    ENV.search_model_path.read_text()
                ).search,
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
    result = await search_algorithm.regular(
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
    result = await search_algorithm.collide(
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
