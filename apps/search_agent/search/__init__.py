"""Public search contracts and implementations."""

from __future__ import annotations

from search_agent.search.array_graph import ArrayGraph
from search_agent.search.contracts import (
    CollideSearchResult,
    EdgeConstraints,
    MeetingResult,
    RegularSearchResult,
    SearchAlgorithms,
)
from search_agent.search.igraph_search import IgraphSearch
from search_agent.search.scoring import (
    AStarScorer,
    BreadthFirstScorer,
    DepthFirstScorer,
    GreedyScorer,
    Heuristic,
    InformedScorer,
    PredictedCostHeuristic,
    RandomScorer,
    Scorer,
    SearchNode,
    UniformCostScorer,
    UninformedScorer,
    WordEmbeddingSimilarityHeuristic,
)
from search_agent.search.search import (
    MIN_EDGE_COST,
    FrontierSelection,
    GeneralisedShortestPathSearch,
    SearchEdge,
)

# Declare the supported imports exposed by the search package.
__all__ = [
    "MIN_EDGE_COST",
    "AStarScorer",
    "ArrayGraph",
    "BreadthFirstScorer",
    "CollideSearchResult",
    "DepthFirstScorer",
    "EdgeConstraints",
    "FrontierSelection",
    "GeneralisedShortestPathSearch",
    "GreedyScorer",
    "Heuristic",
    "IgraphSearch",
    "InformedScorer",
    "MeetingResult",
    "PredictedCostHeuristic",
    "RandomScorer",
    "RegularSearchResult",
    "Scorer",
    "SearchAlgorithms",
    "SearchEdge",
    "SearchNode",
    "UniformCostScorer",
    "UninformedScorer",
    "WordEmbeddingSimilarityHeuristic",
]
