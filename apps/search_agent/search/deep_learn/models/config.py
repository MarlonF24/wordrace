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
    PositiveInt,
    TypeAdapter,
    model_validator,
)

from search_agent.search.deep_learn.features.graph import landmarks_from_width
from search_agent.search.deep_learn.features.lookup import GraphFeatureSettings


class FeatureInputs(BaseModel):
    """Select groups from the common numerical input row.

    Attributes:
        language: All language values, all except the elementwise product vector,
            or none. Every choice retains game-rule flags. The three scalar
            similarity scores remain when only the product vector is removed.
        graph_feature_count: Number of graph columns appended after the base row.
            Zero requires no graph inputs. Their ordered names and reference-word
            identities are recorded and validated by the model's serving bundle.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    language: Literal["all", "without_product", "none"] = "all"
    graph_feature_count: Annotated[int, Field(ge=0)] = 0


class EndpointProjection(BaseModel):
    """Configure the numerical representations of source, target and context.

    Attributes:
        width: Number of values in each of the three projected representations.
        include_graph: Include each word's own graph measurements alongside its
            language vector. Shared measurements remain in the context representation.
        shared_weights: Apply the same learned projection to source and target.
            False learns separate projections for their different directed-route roles.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    width: PositiveInt = 128
    include_graph: bool = False
    shared_weights: bool = True


class AttentionLayers(BaseModel):
    """Choose how endpoint/context representations exchange information.

    Attributes:
        layers: Number of transformer layers applied to each word pair.
        heads: Number of parallel attention comparisons. Must divide projection width.
        dropout: Fraction of hidden values randomly omitted during training, in [0, 1).
            Prediction keeps all values.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    layers: PositiveInt = 2
    heads: PositiveInt = 4
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.1


class NeuralSettings(BaseModel):
    """Common feature selection and output meaning for neural distance models.

    Attributes:
        features: Information selected from complete base-plus-graph input rows.
        distance_categories: None predicts distance directly. An integer adds one
            score per distance group. With 17 groups, indices 0 through 15 mean
            those exact move counts and index 16 includes every longer distance.
            Averaging group indices by predicted probabilities gives the estimate,
            so 17 groups cannot estimate a distance above 16 moves. Reachability
            is always a separate output. DenseMLPSettings requires direct regression.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    features: FeatureInputs = Field(default_factory=FeatureInputs)
    distance_categories: Annotated[int, Field(ge=2)] | None = None


class DenseMLPSettings(NeuralSettings):
    """Choose the dense MLP whose layer widths halve from its selected input size.

    Attributes:
        architecture: Select the original dense network implementation.
        distance_categories: This family predicts a scalar distance directly.
    """

    architecture: Literal["dense_mlp"] = "dense_mlp"

    @model_validator(mode="after")
    def require_direct_distance(self) -> Self:
        """Keep the dense network's scalar distance head consistent with its implementation."""
        if self.distance_categories is not None:
            raise ValueError("The dense MLP predicts distance directly.")
        return self


class ResidualMLPSettings(NeuralSettings):
    """Choose a projection followed by additive corrections to its hidden vector.

    Attributes:
        architecture: Select the residual MLP implementation.
        width: Number of hidden values retained across correction blocks.
        blocks: Number of additive correction blocks.
        dropout: Fraction of hidden values omitted during block training. Prediction
            keeps all values.
    """

    architecture: Literal["residual_mlp"] = "residual_mlp"
    width: PositiveInt = 256
    blocks: PositiveInt = 2
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.1


class EndpointSettings(NeuralSettings):
    """Common inputs and hidden sizes for models that represent words separately.

    Attributes:
        endpoint: How source, target and shared context become numerical vectors.
        width: Number of hidden values after joining the three representations.
        graph_feature_setting: Explicit layout for per-word graph measurements.
        include_pair_features: Include similarities and joint graph measurements in
            context. False retains rule flags alone for a matched IQE input comparison.
    """

    endpoint: EndpointProjection = Field(default_factory=EndpointProjection)
    width: PositiveInt = 256
    graph_feature_setting: GraphFeatureSettings | None = None
    include_pair_features: bool = True

    @model_validator(mode="after")
    def require_endpoint_inputs(self) -> Self:
        """Require language vectors and a recognized graph layout when assigned to words."""
        if self.features.language == "none" and not (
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
            landmarks_from_width(self.features.graph_feature_count)
        return self


class EndpointMLPSettings(EndpointSettings):
    """Join projected source, target and context vectors without attention.

    Attributes:
        architecture: Select the endpoint MLP implementation.
    """

    architecture: Literal["endpoint_mlp"] = "endpoint_mlp"


class EndpointAttentionSettings(EndpointSettings):
    """Exchange information between source, target and context before joining them.

    Attributes:
        architecture: Select the endpoint-attention implementation.
        attention: Layer count, head count and training dropout.
    """

    architecture: Literal["endpoint_attention"] = "endpoint_attention"
    attention: AttentionLayers = Field(default_factory=AttentionLayers)

    @model_validator(mode="after")
    def require_equal_attention_heads(self) -> Self:
        """Partition each projected representation into equally sized attention heads."""
        if self.endpoint.width % self.attention.heads:
            raise ValueError(
                "Endpoint projection width must be divisible by attention heads."
            )
        return self


class IQESettings(NeuralSettings):
    """Estimate directed distances with a rule-conditioned shared word encoder.

    An interval quasimetric embedding (IQE) represents asymmetric distances while
    obeying the triangle inequality. These constraints apply separately for each
    fixed set of rules. They do not guarantee accurate or admissible graph distances.

    Attributes:
        architecture: Select the official torchqmet IQE distance component.
        graph: Layout of independent per-word graph inputs, or None without graph inputs.
            Pair-dependent graph values are excluded from the distance encoder.
        width: Number of values in the shared encoder's hidden layer.
        latent_width: Number of encoded values describing a word under fixed rules.
        dimensions_per_component: Number of latent coordinates combined into one IQE
            component. Must divide latent_width. See torchqmet.IQE.
        reduction: Combine component distances by their sum or the library's learned
            convex combination of their maximum and mean.
    """

    architecture: Literal["iqe"] = "iqe"
    graph: GraphFeatureSettings | None = None
    width: PositiveInt = 128
    latent_width: PositiveInt = 128
    dimensions_per_component: PositiveInt = 16
    reduction: Literal["sum", "maxmean"] = "maxmean"

    @model_validator(mode="after")
    def require_distance_inputs(self) -> Self:
        """Check endpoint layout and scalar-distance requirements before constructing layers."""
        # The IQE head outputs one continuous distance, with no categorical projection.
        if self.distance_categories is not None:
            raise ValueError("IQE predicts continuous distances directly.")
        if self.latent_width % self.dimensions_per_component:
            raise ValueError(
                "IQE latent_width must be divisible by dimensions_per_component."
            )

        # Require enough per-word information and one authoritative graph layout.
        expected = self.graph.column_count if self.graph else 0
        if self.features.graph_feature_count != expected:
            raise ValueError(
                "IQE graph settings must match the declared graph feature count."
            )
        if not self.graph and self.features.language == "none":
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
MODEL_SETTINGS = TypeAdapter(ModelSettings)
