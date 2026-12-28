"""Learn rule-conditioned route costs with the official torchqmet IQE head.

For fixed rules, each word always receives the same encoded representation.
The shared encoder excludes pair-dependent features, separate endpoint weights,
and dropout. IQE then preserves zero self-distance and the triangle inequality
while allowing different distances in opposite directions. A separate classifier
handles unreachable pairs, whose infinite distance cannot be regressed directly.
"""

from __future__ import annotations

import torch
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.common import (
    NeuralCostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    IQESettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    CostPredictionBatch,
)
from torch import Tensor, nn


class IQECostModel(NeuralCostModel[IQESettings]):
    """Represent each word under the selected rules and compare it with IQE."""

    source_columns: Tensor
    """Complete-input column indices describing the source independently."""
    target_columns: Tensor
    """Corresponding indices describing the target independently."""
    rule_columns: Tensor
    """Word-form, field and POS flags shared by both endpoints."""

    def __init__(self, settings: IQESettings) -> None:
        """Construct the common encoder and checked graph-column assignment.

        Args:
            settings: Encoder dimensions, graph layout and IQE component settings."""
        super().__init__(settings)

        # Read endpoint columns from the feature owners rather than repeating their order.
        source, target = [], []
        if settings.features.language:
            source_slice = COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING]
            target_slice = COST_FEATURE_SLICES[FeatureGroup.TARGET_EMBEDDING]
            source.extend(range(source_slice.start, source_slice.stop))
            target.extend(range(target_slice.start, target_slice.stop))
        if settings.graph_feature_setting:
            graph_source, graph_target = (
                settings.graph_feature_setting.endpoint_columns()
            )
            source.extend(COST_FEATURE_COUNT + index for index in graph_source)
            target.extend(COST_FEATURE_COUNT + index for index in graph_target)
        rules = list(
            range(
                COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start, COST_FEATURE_COUNT
            )
        )
        self.register_buffer("source_columns", torch.tensor(source), persistent=False)
        self.register_buffer("target_columns", torch.tensor(target), persistent=False)
        self.register_buffer("rule_columns", torch.tensor(rules), persistent=False)
        self.input_width = len(source) + len(rules)
        """Number of independent values per endpoint, including rules."""

        # Equal word/rule inputs must receive equal representations in every pair.
        self.encoder = nn.Sequential(
            nn.Linear(self.input_width, settings.width),
            nn.GELU(),
            nn.Linear(settings.width, settings.latent_width),
        )
        """One deterministic network used for both words and every pair."""
        # Load the optional IQE implementation only when this family is selected.
        from torchqmet import IQE

        self.quasimetric = IQE(
            input_size=settings.latent_width,
            dim_per_component=settings.dimensions_per_component,
            reduction=settings.reduction,
        )
        """Official IQE component producing nonnegative asymmetric costs."""

        # Reachability can depend on endpoint order and need not obey distance geometry.
        self.reachability_head = nn.Sequential(
            nn.Linear(2 * settings.latent_width + len(rules), settings.width),
            nn.GELU(),
            nn.Linear(settings.width, 1),
        )
        """Classifier of ordered encoded pairs under the selected rules."""

    def forward(self, features: Tensor) -> CostPredictionBatch:
        """Predict full input rows, preserving the per-rule quasimetric structure.

        Args:
            features: Complete language/rule columns followed by graph columns in
                the layout specified by settings.graph_feature_setting. Pair-dependent values can be
                present in the row, but are excluded from the shared word encoder.

        Returns:
            Finite directed costs and untransformed reachability scores for each row.
            Cost losses must exclude the dataset's -1 unreachable labels.
        """
        # Condition both words on the same rules using the same encoder weights.
        rules = features[:, self.rule_columns]
        source = self.encoder(
            torch.cat((features[:, self.source_columns], rules), dim=-1)
        )
        target = self.encoder(
            torch.cat((features[:, self.target_columns], rules), dim=-1)
        )

        # Keep the structured distance free of arbitrary pair-dependent corrections.
        cost = self.quasimetric(source, target)
        reachable = self.reachability_head(
            torch.cat((source, target, rules), dim=-1)
        ).squeeze(-1)
        return CostPredictionBatch(cost, reachable)
