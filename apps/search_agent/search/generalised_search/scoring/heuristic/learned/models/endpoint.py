"""Project source, target and context separately, with optional attention within a pair."""

from __future__ import annotations

import torch
from search_agent.db import EMBEDDING_DIMENSION
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.index import (
    endpoint_feature_columns,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.common import (
    NeuralCostModel,
    predictions_from_heads,
    selected_columns,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    EndpointAttentionSettings,
    EndpointMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    CostPredictionBatch,
)
from torch import Tensor, nn


class EndpointCostModel(
    NeuralCostModel[EndpointMLPSettings | EndpointAttentionSettings]
):
    """Represent source, target and shared context separately before predicting.

    Attributes:
        settings: Input assignment, projection widths and optional attention layers.
        columns: Indices retained after configured feature removal.
        input_width: Number of retained inputs across all three representations.
        source_columns: Source embedding and optionally its graph measurements.
        target_columns: Target embedding and optionally its graph measurements.
        context_columns: Retained inputs describing rules or the pair jointly.
        word_projection: Source projection, also used for targets when sharing weights.
        target_projection: Separate target projection, or None when weights are shared.
        context_projection: Projection of shared information to one context vector.
        roles: Learned vectors distinguishing source, target and shared context.
        contextualize: Transformer layers used by the attention configuration.
        trunk: Combines the three representations into one hidden vector.
        cost_head: Output layer for direct cost or cost-group scores.
        reachability_head: Output layer for the untransformed reachability score.
    """

    columns: Tensor
    source_columns: Tensor
    target_columns: Tensor
    context_columns: Tensor

    def __init__(
        self, settings: EndpointMLPSettings | EndpointAttentionSettings
    ) -> None:
        """Construct endpoint projections and optional attention from ModelSettings."""
        # Assign input columns to the word they describe, leaving joint information in context.
        super().__init__(settings)
        columns = selected_columns(settings)
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        self.input_width = len(columns)
        source_columns = (
            list(range(EMBEDDING_DIMENSION)) if settings.features.language else []
        )
        target_columns = (
            list(range(EMBEDDING_DIMENSION, 2 * EMBEDDING_DIMENSION))
            if settings.features.language
            else []
        )
        if settings.endpoint.include_graph:
            source_graph, target_graph = (
                settings.graph_feature_setting.endpoint_columns()
                if settings.graph_feature_setting
                else endpoint_feature_columns(settings.features.graph_feature_count)
            )
            source_columns += [COST_FEATURE_COUNT + column for column in source_graph]
            target_columns += [COST_FEATURE_COUNT + column for column in target_graph]
        self.register_buffer(
            "source_columns", torch.tensor(source_columns), persistent=False
        )
        self.register_buffer(
            "target_columns", torch.tensor(target_columns), persistent=False
        )
        endpoint_columns = set(source_columns + target_columns)
        context_columns = [index for index in columns if index not in endpoint_columns]
        if not settings.include_pair_features:
            context_columns = list(
                range(
                    COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start,
                    COST_FEATURE_COUNT,
                )
            )
        self.register_buffer(
            "context_columns", torch.tensor(context_columns), persistent=False
        )
        self.word_projection = nn.Linear(len(source_columns), settings.endpoint.width)
        self.target_projection = (
            None
            if settings.endpoint.shared_weights
            else nn.Linear(len(target_columns), settings.endpoint.width)
        )
        self.context_projection = nn.Linear(
            len(context_columns), settings.endpoint.width
        )
        self.roles = nn.Parameter(torch.empty(3, settings.endpoint.width))
        nn.init.normal_(self.roles, std=0.02)
        # Only the attention variant lets the three tokens exchange information.
        if isinstance(settings, EndpointAttentionSettings):
            layer = nn.TransformerEncoderLayer(
                d_model=settings.endpoint.width,
                nhead=settings.attention.heads,
                dim_feedforward=4 * settings.endpoint.width,
                dropout=settings.attention.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.contextualize = nn.TransformerEncoder(
                layer, num_layers=settings.attention.layers, enable_nested_tensor=False
            )
        self.trunk = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(3 * settings.endpoint.width, settings.width),
            nn.GELU(),
            nn.LayerNorm(settings.width),
        )
        # Both outputs use the contextualized representation of the same word pair.
        self.cost_head = nn.Linear(settings.width, settings.cost_categories or 1)
        self.reachability_head = nn.Linear(settings.width, 1)

    def forward(self, features: Tensor) -> CostPredictionBatch:
        """Predict one ordered word pair per complete base-plus-graph input row.

        Attention compares source, target and context within each row. Examples
        never exchange information with other examples in the batch.
        """
        # Construct three role-specific representations for each word pair.
        tokens = (
            torch.stack(
                (
                    self.word_projection(features[:, self.source_columns]),
                    (
                        self.target_projection
                        if self.target_projection is not None
                        else self.word_projection
                    )(features[:, self.target_columns]),
                    self.context_projection(features[:, self.context_columns]),
                ),
                dim=1,
            )
            + self.roles
        )

        # Optionally exchange information before combining representations for the output layers.
        if isinstance(self.settings, EndpointAttentionSettings):
            tokens = self.contextualize(tokens)
        state = self.trunk(tokens)
        return predictions_from_heads(
            self.cost_head(state),
            self.reachability_head(state),
            self.settings.cost_categories is not None,
        )
