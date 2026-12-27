"""Refine selected word-pair features through additive neural correction blocks."""

from __future__ import annotations

import torch
from search_agent.search.generalised_search.scoring.heuristic.learned.models.common import (
    NeuralCostModel,
    predictions_from_heads,
    selected_columns,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    ResidualMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    CostPredictionBatch,
)
from torch import Tensor, nn


class ResidualBlock(nn.Module):
    """Learn a correction to an example's current internal representation.

    The output is the input plus a normalized two-layer update. This lets the block
    refine useful information without having to reconstruct the whole input vector.

    Attributes:
        update: Layer normalization, two linear layers, GELU activation, and optional
            training dropout used to calculate the correction.
    """

    def __init__(self, width: int, dropout: float) -> None:
        """Create an update that preserves the number of hidden values.

        Args:
            width: Number of values in each input and output row. Must match the network
                representation passed to `forward`.
            dropout: Fraction of intermediate values zeroed during training, in [0, 1).
        """
        super().__init__()
        self.update = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, state: Tensor) -> Tensor:
        """Add the learned correction to a batch of internal vectors.

        Args:
            state: Tensor of shape (examples, width), where width is set at
                construction.

        Returns:
            A tensor of the same shape. Each row is processed independently.
        """
        return state + self.update(state)


class ResidualCostModel(NeuralCostModel[ResidualMLPSettings]):
    """Refine a representation of all selected inputs through additive corrections.

    Attributes:
        settings: Model dimensions, feature choices and output representation.
        columns: Retained indices in each complete base-plus-graph input row.
        input_width: Number of retained inputs passed to the first linear layer.
        trunk: Initial projection followed by residual blocks and normalization.
        cost_head: Output layer for direct cost or cost-group scores.
        reachability_head: Output layer for the untransformed reachability score.
    """

    columns: Tensor

    def __init__(self, settings: ResidualMLPSettings) -> None:
        """Construct a residual network from validated hidden sizes and feature choices."""
        # Select inputs once so inference and training use identical feature removal.
        super().__init__(settings)
        columns = selected_columns(settings)
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        self.input_width = len(columns)
        # Refine the projected input vector while preserving its width.
        self.trunk = nn.Sequential(
            nn.Linear(self.input_width, settings.width),
            nn.GELU(),
            *[
                ResidualBlock(settings.width, settings.dropout)
                for _ in range(settings.blocks)
            ],
            nn.LayerNorm(settings.width),
        )
        # Predict cost and reachability from the same internal representation.
        self.cost_head = nn.Linear(settings.width, settings.cost_categories or 1)
        self.reachability_head = nn.Linear(settings.width, 1)

    def forward(self, features: Tensor) -> CostPredictionBatch:
        """Predict complete base-plus-graph rows using the selected numerical inputs."""
        state = self.trunk(features[:, self.columns])
        return predictions_from_heads(
            self.cost_head(state),
            self.reachability_head(state),
            self.settings.cost_categories is not None,
        )
