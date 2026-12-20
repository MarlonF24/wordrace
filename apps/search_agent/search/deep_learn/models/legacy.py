"""Read the fixed settings schema stored in the first generation of trained models.

This module translates archived settings into current typed settings. New model
families are configured in models.config and do not require changes here.
"""

from __future__ import annotations

from typing import Annotated, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from search_agent.search.deep_learn.models.config import (
    AttentionLayers,
    DenseMLPSettings,
    EndpointAttentionSettings,
    EndpointMLPSettings,
    EndpointProjection,
    FeatureInputs,
    ModelSettings,
    ResidualMLPSettings,
)


class LegacyModelSettings(BaseModel):
    """Validate the flat fields written with version-1 neural weights.

    Attributes:
        architecture: Archived name of the dense, residual or endpoint family.
        drop_product: Exclude the elementwise language-vector product.
        drop_language: Exclude every language feature, taking precedence over drop_product.
        structural_width: Number of graph measurements after the base columns.
        width: Number of hidden values in residual and endpoint networks.
        token_width: Number of values in each endpoint/context representation.
        blocks: Residual block count, or transformer layer count for attention.
        heads: Number of attention heads per transformer layer.
        dropout: Fraction of hidden values omitted during training.
        endpoint_context: Include each word's own graph values in its projection.
        shared_word_projection: Use the same projection for source and target.
        distance_categories: Number of predicted distance groups, or None for a scalar.
            See NeuralSettings.distance_categories for the meaning of the final group.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    architecture: Literal["baseline", "residual", "pair_mlp", "pair_attention"] = (
        "baseline"
    )
    drop_product: bool = False
    drop_language: bool = False
    structural_width: int = 0
    width: int = 256
    token_width: int = 128
    blocks: int = 2
    heads: int = 4
    dropout: float = 0.1
    endpoint_context: bool = False
    shared_word_projection: bool = True
    distance_categories: int | None = None

    def to_current(self) -> ModelSettings:
        """Express the archived recipe through the current family's checked fields."""
        # Apply the archived precedence rule before constructing validated feature choices.
        language: Literal["all", "without_product", "none"] = "all"
        if self.drop_product:
            language = "without_product"
        if self.drop_language:
            language = "none"
        features = FeatureInputs(
            language=language, graph_feature_count=self.structural_width
        )

        # Convert the two families that process complete feature rows directly.
        match self.architecture:
            case "baseline":
                return DenseMLPSettings(
                    features=features, distance_categories=self.distance_categories
                )
            case "residual":
                return ResidualMLPSettings(
                    features=features,
                    distance_categories=self.distance_categories,
                    width=self.width,
                    blocks=self.blocks,
                    dropout=self.dropout,
                )

        # Both endpoint families share the same projection options. Only attention
        # consumes transformer-layer, head-count and dropout settings.
        endpoint = EndpointProjection(
            width=self.token_width,
            include_graph=self.endpoint_context,
            shared_weights=self.shared_word_projection,
        )
        match self.architecture:
            case "pair_mlp":
                return EndpointMLPSettings(
                    features=features,
                    distance_categories=self.distance_categories,
                    endpoint=endpoint,
                    width=self.width,
                )
            case "pair_attention":
                return EndpointAttentionSettings(
                    features=features,
                    distance_categories=self.distance_categories,
                    endpoint=endpoint,
                    width=self.width,
                    attention=AttentionLayers(
                        layers=self.blocks, heads=self.heads, dropout=self.dropout
                    ),
                )
            case _:
                assert_never(self.architecture)


type SavedModelSettings = Annotated[
    ModelSettings | LegacyModelSettings, Field(discriminator="architecture")
]
_SAVED_SETTINGS = TypeAdapter(SavedModelSettings)


def read_model_settings(values: object) -> ModelSettings:
    """Parse current or archived fields using their declared architecture discriminator.

    Pydantic checks field names and selects the schema. Archived settings are then
    translated once. Callers receive the current typed model settings in both cases.
    """
    settings = _SAVED_SETTINGS.validate_python(values)
    return (
        settings.to_current() if isinstance(settings, LegacyModelSettings) else settings
    )
