"""Dense multilayer networks for distance and reachability prediction.

DenseDistanceNetwork preserves the parameter names used by the original service.
DenseDistanceModel adds configurable selection from the shared feature layout.
Neither implementation imports training libraries.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from search_agent.search.deep_learn.features.language import (
    COST_FEATURE_COUNT,
)
from search_agent.search.deep_learn.models.common import (
    selected_columns,
)
from search_agent.search.deep_learn.models.config import (
    DenseMLPSettings,
)
from search_agent.search.deep_learn.models.outputs import CostPrediction


class DenseDistanceNetwork(nn.Module):
    """Predict directed move count and reachability using fully connected layers.

    A shared sequence processes each row, then separate heads produce the two
    CostPrediction outputs. The default width and parameter names must match the
    tensors stored in plain serving-weight files.

    Attributes:
        SHARED_WIDTH_FLOOR: Stop halving shared-layer widths once a width is at most
            this threshold. A final width can therefore be smaller than the threshold.
        HEAD_WIDTH_FLOOR: Corresponding stopping threshold for prediction-head widths.
        WIDTH_SHRINK_FACTOR: Divisor used when creating the next narrower hidden layer.
        OUTPUT_WIDTH: One scalar output per head and example.
        model: Shared feature-processing layers.
        cost_head: Layers producing the remaining-distance estimate.
        reachable_head: Layers producing the raw reachability logit.
    """

    SHARED_WIDTH_FLOOR = 256
    HEAD_WIDTH_FLOOR = 64
    WIDTH_SHRINK_FACTOR = 2
    OUTPUT_WIDTH = 1

    def __init__(self, input_feature_count: int = COST_FEATURE_COUNT) -> None:
        """Construct dense layers for a declared feature width.

        Args:
            input_feature_count: Number of numeric columns consumed by the first layer.
                The default matches COST_FEATURE_COUNT and the serving checkpoint.
                Experimental feature removal/appending supplies another selected width.
        """
        super().__init__()
        shared_widths = self._halving_widths(
            input_feature_count, self.SHARED_WIDTH_FLOOR
        )
        shared_output_width = shared_widths[-1]
        head_widths = self._halving_widths(shared_output_width, self.HEAD_WIDTH_FLOOR)

        # Attribute names are part of the persisted state-dict key layout.
        self.model = self._mlp(input_feature_count, shared_widths)
        self.cost_head = self._mlp(
            shared_output_width, [*head_widths[1:], self.OUTPUT_WIDTH]
        )
        self.reachable_head = self._mlp(
            shared_output_width, [*head_widths[1:], self.OUTPUT_WIDTH]
        )

    @classmethod
    def _halving_widths(cls, input_width: int, floor: int) -> list[int]:
        """Return hidden widths that halve until a width is at most ``floor``.

        Args:
            input_width: Width before the first generated layer.
            floor: Threshold at which halving stops. The final width can be smaller.

        Returns:
            Monotonically shrinking widths, including ``input_width``.
        """
        widths = [input_width]
        while widths[-1] > floor:
            widths.append(widths[-1] // cls.WIDTH_SHRINK_FACTOR)
        return widths

    @staticmethod
    def _mlp(input_width: int, output_widths: list[int]) -> nn.Sequential:
        """Build a ReLU MLP ending at the last requested width.

        Args:
            input_width: Width consumed by the first linear layer.
            output_widths: Output width for every successive linear layer.

        Returns:
            Sequential linear network with ReLUs between layers.
        """
        layers: list[nn.Module] = []
        for width in output_widths:
            layers.append(nn.Linear(input_width, width))
            if width != output_widths[-1]:
                layers.append(nn.ReLU())
            input_width = width
        return nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> CostPrediction:
        """Return one cost and raw reachability logit for each input row."""
        features = self.model(input)
        return CostPrediction(
            cost=self.cost_head(features).squeeze(-1),
            reachable_logit=self.reachable_head(features).squeeze(-1),
        )


class DenseDistanceModel(nn.Module):
    """Apply the dense network to the input columns selected by DenseMLPSettings.

    Attributes:
        settings: Architecture and feature choices saved with the model's weights.
        columns: Retained indices in the complete input row, on the model's device.
        input_width: Number of retained numeric inputs.
        baseline: DenseDistanceNetwork submodule. The attribute name is retained
            because trained weight files use it as their parameter-key prefix.
    """

    columns: Tensor

    def __init__(self, settings: DenseMLPSettings) -> None:
        """Construct dense layers at the width implied by the selected input columns."""
        # Preserve the input layout even when an experiment removes selected features.
        super().__init__()
        self.settings = settings
        columns = selected_columns(settings)
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        self.input_width = len(columns)
        self.baseline = DenseDistanceNetwork(input_feature_count=self.input_width)

    def forward(self, features: Tensor) -> CostPrediction:
        """Predict complete base-plus-graph rows after applying the recorded selection."""
        return self.baseline(features[:, self.columns])
