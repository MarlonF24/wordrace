"""Inference-safe public API for the learned cost model."""

from search_agent.search.deep_learn.cost_model import (
    CostApproximation,
    CostApproximationLoss,
)

__all__ = [
    "CostApproximation",
    "CostApproximationLoss",
]
