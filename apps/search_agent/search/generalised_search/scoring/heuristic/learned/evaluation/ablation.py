"""Measure feature-group sensitivity of trained cost/reachability outputs.

Captum assigns one repeated attribution to every column in an ablated group.
Keep one column per group, not the sum over its width. Zero ablation can create
unrealistic masks or embeddings. This measures model sensitivity rather than
causal importance or the value of removing a feature and retraining.
"""

from __future__ import annotations

from collections.abc import Iterable

import polars as pl
import torch
from captum.attr import FeatureAblation
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
    NeuralModel,
)
from torch import Tensor, nn


class PredictionHeads(nn.Module):
    """Adapt named prediction outputs into the two-column tensor Captum expects.

    Attributes:
        model: Trained neural model whose weights are inspected without updates.
    """

    def __init__(self, model: NeuralModel) -> None:
        """Store the already-trained model without changing its parameters."""
        super().__init__()
        self.model = model

    def forward(self, features: Tensor) -> Tensor:
        """Keep the two outputs in a fixed order for per-head ablation.

        Args:
            features: Word-pair matrix using the wrapped predictor's input layout.

        Returns:
            Tensor (examples, 2): cost first, reachability logit second.
        """
        prediction = self.model(features)
        return torch.stack((prediction.cost, prediction.reachable_logit), dim=1)


def feature_attributions(
    model: NeuralModel,
    batches: Iterable[tuple[Tensor, Tensor]],
    device: torch.device,
) -> pl.DataFrame:
    """Summarize absolute feature-group attributions over every supplied row.

    Args:
        model: Trained predictor whose weights are being inspected.
        batches: Usually the validation partition, yielding features and labels.
        device: Device for model execution and Captum perturbations.

    The supplied model is moved to device and switched to evaluation mode.
    Appended graph columns, when present, are ablated together as graph_features.
    Base-feature groups follow COST_FEATURE_SLICES.

    Returns:
        One row per head/group, with row count, mean absolute attribution, and
        population standard deviation. Storage is rows × groups rather than
        rows × feature columns. Empty input raises ValueError.
    """
    # Use the same column boundaries as dataset creation and model inference.
    groups = dict(COST_FEATURE_SLICES)
    model.to(device).eval()
    ablator = FeatureAblation(PredictionHeads(model))
    attributes: dict[str, list[Tensor]] = {"cost": [], "reachability_logit": []}

    # Append each batch once. Unequal final batches retain their correct row weight.
    for features, _ in batches:
        groups = dict(COST_FEATURE_SLICES)
        if features.shape[1] > COST_FEATURE_COUNT:
            groups[FeatureGroup.GRAPH_FEATURES] = slice(
                COST_FEATURE_COUNT, features.shape[1]
            )
        mask = torch.empty((1, features.shape[1]), dtype=torch.long, device=device)
        for group_index, columns in enumerate(groups.values()):
            mask[:, columns] = group_index
        first_columns = [columns.start for columns in groups.values()]
        for head_index, values in enumerate(attributes.values()):
            attributed = ablator.attribute(
                features.to(device), feature_mask=mask, target=head_index
            )
            values.append(attributed[:, first_columns].detach().abs().cpu())
    if not attributes["cost"]:
        raise ValueError("Feature attribution requires at least one batch.")

    # Each retained column represents one complete ablated feature group.
    rows = []
    for head, values in attributes.items():
        combined = torch.cat(values)
        for name, mean, std in zip(
            groups,
            combined.mean(0).tolist(),
            combined.std(0, correction=0).tolist(),
            strict=True,
        ):
            rows.append(
                {
                    "head": head,
                    "group": name.value,
                    "rows": len(combined),
                    "mean_absolute_attribution": mean,
                    "standard_deviation": std,
                }
            )
    return pl.DataFrame(rows)
