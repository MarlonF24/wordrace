"""Validate the inputs and options used by each neural model family.

The discriminated union selects a family through architecture. Pydantic rejects
options belonging to another family. Feature choices describe information a model
uses. A serving bundle separately records the ordered graph-feature names and
reference tables, since matching a tensor width alone does not establish meaning.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    TypeAdapter,
    model_validator,
)

from ..features.graph.index import (
    landmark_count_from_feature_width,
)
from ..features.graph.lookup import (
    GraphFeatureSettings,
)


class FeatureInputSettings(BaseModel):
    """Select groups from the common numerical input row."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    language: bool = True
    """Include endpoint language vectors, their difference and scalar similarities."""
    graph_feature_count: NonNegativeInt = 0
    """Number of graph columns appended after the base row.
    Zero requires no graph inputs. Their ordered names and reference-word
    identities are recorded and validated by the model's serving bundle."""


class EndpointProjectionSettings(BaseModel):
    """Configure the numerical representations of source, target and context."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    width: PositiveInt = 128
    """Number of values in each of the three projected representations."""
    include_graph: bool = False
    """Include each word's own graph measurements alongside its
    language vector. Shared measurements remain in the context representation."""
    shared_weights: bool = True
    """Apply the same learned projection to source and target.
    False learns separate projections for their different directed-route roles."""


class AttentionLayerSettings(BaseModel):
    """Choose how endpoint/context representations exchange information."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    layers: PositiveInt = 2
    """Number of transformer layers applied to each word pair."""
    heads: PositiveInt = 4
    """Number of parallel attention comparisons. Must divide projection width."""
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.1
    """Fraction of hidden values randomly omitted during training, in [0, 1).
    Prediction keeps all values."""


class NeuralModelSettings(BaseModel, frozen=True):
    """Common feature selection and output meaning for neural cost models."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    features: FeatureInputSettings = Field(default_factory=FeatureInputSettings)
    """Information selected from complete base-plus-graph input rows."""
    cost_categories: Annotated[int, Field(ge=2)] | None = None
    """None predicts cost directly. An integer adds one
    score per cost group. With 17 groups, indices 0 through 15 mean
    those integer cost values and index 16 includes every larger cost.
    Averaging group indices by predicted probabilities gives the estimate,
    so 17 groups cannot estimate a cost above 16 cost units. Reachability
    is always a separate output. DenseMLPSettings requires direct regression."""


class DenseMLPSettings(NeuralModelSettings, frozen=True):
    """Choose the dense MLP whose layer widths halve from its selected input size."""

    architecture: Literal["dense_mlp"] = "dense_mlp"
    """Select the original dense network implementation."""

    cost_categories: None = None
    """This family predicts a scalar cost directly."""


class ResidualMLPSettings(NeuralModelSettings, frozen=True):
    """Choose a projection followed by additive corrections to its hidden vector."""

    architecture: Literal["residual_mlp"] = "residual_mlp"
    """Select the residual MLP implementation."""
    width: PositiveInt = 256
    """Number of hidden values retained across correction blocks."""
    blocks: PositiveInt = 2
    """Number of additive correction blocks."""
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.1
    """Fraction of hidden values omitted during block training. Prediction
    keeps all values."""


class EndpointModelSettings(NeuralModelSettings, frozen=True):
    """Common inputs and hidden sizes for models that represent words separately."""

    endpoint: EndpointProjectionSettings = Field(
        default_factory=EndpointProjectionSettings
    )
    """How source, target and shared context become numerical vectors."""
    width: PositiveInt = 256
    """Number of hidden values after joining the three representations."""
    graph_feature_setting: GraphFeatureSettings | None = None
    """Explicit layout for per-word graph measurements."""
    include_pair_features: bool = True
    """Include similarities and joint graph measurements in
    context. False retains rule flags alone for a matched IQE input comparison."""

    @model_validator(mode="after")
    def require_endpoint_inputs(self) -> Self:
        """Require language vectors and a recognized graph layout when assigned to words."""
        if not self.features.language and not (
            self.endpoint.include_graph and self.graph_feature_setting
        ):
            raise ValueError(
                "Endpoint models require language vectors or explicit per-word graph inputs."
            )
        if (
            self.graph_feature_setting
            and self.graph_feature_setting.column_count
            != self.features.graph_feature_count
        ):
            raise ValueError(
                "Endpoint graph settings differ from the declared feature width."
            )
        if self.endpoint.include_graph and self.graph_feature_setting is None:
            landmark_count_from_feature_width(self.features.graph_feature_count)
        return self


class EndpointMLPSettings(EndpointModelSettings, frozen=True):
    """Join projected source, target and context vectors without attention."""

    architecture: Literal["endpoint_mlp"] = "endpoint_mlp"
    """Select the endpoint MLP implementation."""


class EndpointAttentionSettings(EndpointModelSettings, frozen=True):
    """Exchange information between source, target and context before joining them."""

    architecture: Literal["endpoint_attention"] = "endpoint_attention"
    """Select the endpoint-attention implementation."""
    attention: AttentionLayerSettings = Field(default_factory=AttentionLayerSettings)
    """Layer count, head count and training dropout."""

    @model_validator(mode="after")
    def require_equal_attention_heads(self) -> Self:
        """Partition each projected representation into equally sized attention heads."""
        if self.endpoint.width % self.attention.heads:
            raise ValueError(
                "Endpoint projection width must be divisible by attention heads."
            )
        return self


class IQESettings(NeuralModelSettings, frozen=True):
    """Estimate directed costs with a rule-conditioned shared word encoder.

    An interval quasimetric embedding (IQE) represents asymmetric costs while
    obeying the triangle inequality. These constraints apply separately for each
    fixed set of rules. They do not guarantee accurate or admissible graph costs.
    """

    architecture: Literal["iqe"] = "iqe"
    """Select the official torchqmet IQE cost component."""
    graph_feature_setting: GraphFeatureSettings | None = None
    """Layout of independent per-word graph inputs, or None without graph inputs.
    Pair-dependent graph values are excluded from the cost encoder."""
    width: PositiveInt = 128
    """Number of values in the shared encoder's hidden layer."""
    latent_width: PositiveInt = 128
    """Number of encoded values describing a word under fixed rules."""
    dimensions_per_component: PositiveInt = 16
    """Number of latent coordinates combined into one IQE
    component. Must divide latent_width. See torchqmet.IQE."""
    reduction: Literal["sum", "maxmean"] = "maxmean"
    """Combine component costs by their sum or the library's learned
    convex combination of their maximum and mean."""

    @model_validator(mode="after")
    def require_cost_inputs(self) -> Self:
        """Check endpoint layout and scalar-cost requirements before constructing layers."""
        # The IQE head outputs one continuous cost, with no categorical projection.
        if self.cost_categories is not None:
            raise ValueError("IQE predicts continuous costs directly.")
        if self.latent_width % self.dimensions_per_component:
            raise ValueError(
                "IQE latent_width must be divisible by dimensions_per_component."
            )

        # Require enough per-word information and one authoritative graph layout.
        expected = (
            self.graph_feature_setting.column_count if self.graph_feature_setting else 0
        )
        if self.features.graph_feature_count != expected:
            raise ValueError(
                "IQE graph settings must match the declared graph feature count."
            )
        if not self.graph_feature_setting and not self.features.language:
            raise ValueError(
                "IQE needs language vectors or graph inputs to distinguish words."
            )
        return self


type ModelSettings = Annotated[
    DenseMLPSettings
    | ResidualMLPSettings
    | EndpointMLPSettings
    | EndpointAttentionSettings
    | IQESettings,
    Field(discriminator="architecture"),
]
"""Discriminated union selecting and validating one supported neural architecture."""
MODEL_SETTINGS = TypeAdapter(ModelSettings)
"""Pydantic adapter used to parse the complete discriminated model configuration."""
