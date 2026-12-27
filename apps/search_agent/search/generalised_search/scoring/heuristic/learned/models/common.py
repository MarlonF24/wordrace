"""Define the numerical model interface and behavior shared by neural families.

Models consume fully assembled feature rows. Word lookup and input construction
belong to features.lookup.PairFeatureLookup. Neural models expose their settings,
execution device and parameter count directly, without a separate metadata wrapper.
"""

from __future__ import annotations

from typing import Protocol

import torch
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    FeatureInputs,
    ModelSettings,
    NeuralSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    CategoricalCostPredictionBatch,
    CostPredictionBatch,
)
from torch import Tensor, nn


class CostModel(Protocol):
    """Predict assembled numerical rows and describe the inputs they require.

    Neural families and classical estimators implement this interface themselves.
    Their device and feature requirements remain properties of the actual model.
    """

    @property
    def features(self) -> FeatureInputs:
        """Return the language selection and appended graph width required by this model."""
        ...

    @property
    def device(self) -> torch.device:
        """Return the device on which input tensors and model parameters must reside."""
        ...

    @property
    def parameter_count(self) -> int | None:
        """Return the number of neural parameters, or None for classical estimators."""
        ...

    def __call__(self, features: Tensor) -> CostPredictionBatch:
        """Predict cost and reachability for each row in the shared input layout."""
        ...


class NeuralCostModel[Settings: NeuralSettings](nn.Module):
    """Keep a neural family's checked settings with its ordinary PyTorch layers.

    Attributes:
        settings: Family-specific architecture and input choices saved with weights.
            Configure the model's device through PyTorch's normal to() method.

    Subclasses define layers and forward(). This base introduces no layers or
    parameter names, so their saved state dictionaries retain the same structure.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize PyTorch state and retain the family's validated settings."""
        super().__init__()
        self.settings = settings

    @property
    def features(self) -> FeatureInputs:
        """Read required inputs from this model's own settings."""
        return self.settings.features

    @property
    def device(self) -> torch.device:
        """Read the current device from the model's parameters after any to() call."""
        return next(self.parameters()).device

    @property
    def parameter_count(self) -> int:
        """Count all trainable and frozen neural parameter values."""
        return sum(parameter.numel() for parameter in self.parameters())


def selected_columns(settings: ModelSettings) -> list[int]:
    """Locate the input columns permitted by a neural model's feature settings.

    Returned indices refer to complete base-plus-graph rows. Removing language
    inputs keeps the game-rule flags and graph measurements in their original order.
    """
    # Retain permitted groups in their stored order so saved weights keep the
    # same relationship to the values presented during training.
    start = (
        0
        if settings.features.language
        else COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start
    )
    return list(
        range(start, COST_FEATURE_COUNT + settings.features.graph_feature_count)
    )


def predictions_from_heads(
    cost_output: Tensor, reachable: Tensor, grouped: bool
) -> CostPredictionBatch:
    """Convert output-layer values into one cost and reachability score per row.

    Args:
        cost_output: One column for direct regression, or one column per cost group.
        reachable: One untransformed reachability score per row, shaped (rows, 1).
        grouped: Interpret cost columns as group scores. Their softmax-weighted
            group indices give the returned mean. ModelSettings.cost_categories
            explains how the final group includes all longer costs.
    """
    # Convert categorical scores to expected costs while retaining scores for the loss.
    cost = (
        (
            cost_output.softmax(dim=-1)
            * torch.arange(cost_output.shape[-1], device=cost_output.device)
        ).sum(dim=-1)
        if grouped
        else cost_output.squeeze(-1)
    )
    if grouped:
        return CategoricalCostPredictionBatch(cost, reachable.squeeze(-1), cost_output)
    return CostPredictionBatch(cost, reachable.squeeze(-1))
