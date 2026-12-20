"""Select numerical input groups and convert neural output-layer values to predictions."""

from __future__ import annotations

import torch
from torch import Tensor

from search_agent.search.deep_learn.features.language import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.deep_learn.models.config import (
    ModelSettings,
)
from search_agent.search.deep_learn.models.outputs import CostPrediction


def selected_columns(settings: ModelSettings) -> list[int]:
    """Locate the input columns permitted by a neural model's feature settings.

    Returned indices refer to complete base-plus-graph rows. Removing language
    inputs keeps the game-rule flags and graph measurements in their original order.
    """
    # Retain permitted groups in their stored order so saved weights keep the
    # same relationship to the values presented during training.
    product = COST_FEATURE_SLICES[FeatureGroup.PRODUCT_VECTOR]
    return [
        index
        for index in range(COST_FEATURE_COUNT + settings.features.graph_feature_count)
        if (
            settings.features.language != "without_product"
            or index not in range(product.start, product.stop)
        )
        and (
            settings.features.language != "none"
            or index >= COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start
        )
    ]


def predictions_from_heads(
    distance: Tensor, reachable: Tensor, grouped: bool
) -> CostPrediction:
    """Convert output-layer values into one distance and reachability score per row.

    Args:
        distance: One column for direct regression, or one column per distance group.
        reachable: One untransformed reachability score per row, shaped (rows, 1).
        grouped: Interpret distance columns as group scores. Their softmax-weighted
            group indices give the returned mean. ModelSettings.distance_categories
            explains how the final group includes all longer distances.
    """
    # Convert categorical scores to expected move counts while retaining scores for the loss.
    logits = distance if grouped else None
    cost = (
        (
            distance.softmax(dim=-1)
            * torch.arange(distance.shape[-1], device=distance.device)
        ).sum(dim=-1)
        if grouped
        else distance.squeeze(-1)
    )
    return CostPrediction(cost, reachable.squeeze(-1), logits)
