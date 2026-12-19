"""Build experimental networks that estimate distance between two words.

Every network receives the same base feature layout from `cost_model`, optionally
followed by graph statistics. A feature is one numeric input; a hidden width is
the number of numbers the network uses internally to represent an example.

The baseline is a multilayer perceptron (MLP): a sequence of fully connected
layers. The residual network adds learned corrections to an internal vector.
The pair networks first build three smaller vectors, called tokens: one for
each endpoint and one for the game rules and pair/graph features. Attention lets
these three tokens exchange information within one example; it never compares
examples in the batch. `export_model` saves weights and construction settings
without requiring Lightning when the bundle is loaded for prediction.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

import torch
from pydantic import BaseModel, Field, PositiveInt, model_validator
from torch import Tensor, nn

from search_agent.db import EMBEDDING_DIMENSION
from search_agent.search.deep_learn.cost_model import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    CostApproximation,
    CostPrediction,
)


class ModelSettings(BaseModel, extra="forbid", frozen=True):
    """Choose the network and which input information it may use.

    Pair networks use three numeric vectors, called tokens, to represent the
    source word, target word, and game/pair context separately.

    Attributes:
        architecture: "baseline" uses `CostApproximation`; "residual" uses a smaller
            network with additive updates; "pair_mlp" joins three projected tokens;
            "pair_attention" lets those same tokens exchange information first.
        drop_product: Exclude the elementwise embedding-product vector. Other
            language features, including the scalar dot product, remain available.
        drop_language: Exclude both word vectors and every pair-interaction feature.
            Game-rule masks and appended graph columns remain. Only the baseline
            and residual architectures support this option.
        structural_width: Number of graph-feature columns appended after the base
            layout. Zero means no graph features. Must equal the saved graph schema.
        width: Number of hidden values used by the residual and pair networks.
            The baseline chooses its own layer sizes from its selected input width.
        token_width: Number of values in each source, target, or context token.
            Used by the two pair architectures; must be divisible by `heads`.
        blocks: Number of additive blocks in the residual network, or transformer
            layers in the attention network. Ignored by baseline and pair_mlp.
        heads: Number of parallel attention comparisons in each attention layer.
            Each uses `token_width / heads` values; only pair_attention uses them.
        dropout: Fraction in [0, 1) of hidden values randomly set to zero during
            residual or attention training. Zero disables this regularization.
            Prediction keeps all values. Baseline and pair_mlp do not use this setting.

    Example:
        `ModelSettings(architecture="residual", structural_width=78)` accepts the
        full base feature row followed by 78 graph values for the same word pair.
    """

    architecture: Literal["baseline", "residual", "pair_mlp", "pair_attention"] = (
        "baseline"
    )
    drop_product: bool = False
    drop_language: bool = False
    structural_width: int = Field(default=0, ge=0)
    width: PositiveInt = 256
    token_width: PositiveInt = 128
    blocks: PositiveInt = 2
    heads: PositiveInt = 4
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.1

    @model_validator(mode="after")
    def require_attention_dimensions(self) -> Self:
        """Reject attention widths that cannot be split among the heads."""
        # Require equal-sized attention heads before constructing any layers.
        if self.token_width % self.heads:
            raise ValueError("token_width must be divisible by heads.")
        # Pair networks need endpoint tokens, so removing language inputs is invalid.
        if self.drop_language and self.architecture in {"pair_mlp", "pair_attention"}:
            raise ValueError("Pair architectures require the language embeddings.")
        return self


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
            width: Number of values in each input and output row; must match the network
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


class ExperimentModel(nn.Module):
    """Predict move count and reachability for ordered source/target pairs.

    Callers always supply the full input row; the model removes columns itself.
    Graph columns must follow `training.ExperimentIdentity.structural_schema`.
    Not every attribute below exists for every architecture.

    Attributes:
        settings: `ModelSettings` used to construct the network and select inputs.
        columns: Original input-column indices retained after feature removal.
            Stored on the model's device, but reconstructed rather than exported.
        input_width: Number of retained input columns.
        baseline: `CostApproximation` used only by the baseline architecture.
        context_columns: Retained columns after the two endpoint embeddings, used
            only by pair networks. Includes pair geometry, rule masks, and graph data.
        word_projection: Shared linear map that reduces either endpoint embedding
            to `ModelSettings.token_width` values, for pair networks.
        context_projection: Linear map that reduces all context columns to one token.
        roles: Three learned vectors identifying source, target, and context roles,
            so shared endpoint projection does not erase the direction of the pair.
        contextualize: Transformer layers used only by pair_attention to exchange
            information among the three tokens of one example.
        trunk: Layers producing the final hidden representation for non-baseline
            architectures. Pair networks flatten their three tokens before this step.
        distance_head: Linear output layer for the predicted number of moves.
        reachability_head: Linear output layer for the reachability logit; see
            `cost_model.CostPrediction` for its meaning.
    """

    columns: Tensor
    context_columns: Tensor

    def __init__(self, settings: ModelSettings) -> None:
        """Construct the selected network without loading trained weights.

        Args:
            settings: Complete architecture and feature-selection description. Graph
                columns count toward the input width even when language columns are
                removed; callers must retain the original input-column order.
        """
        super().__init__()
        self.settings = settings
        # Keep original column indices so callers always supply the same feature layout.
        product = COST_FEATURE_SLICES["product_vector"]
        columns = [
            index
            for index in range(COST_FEATURE_COUNT + settings.structural_width)
            if (
                not settings.drop_product
                or index not in range(product.start, product.stop)
            )
            and (
                not settings.drop_language
                or index >= COST_FEATURE_SLICES["lemmatized"].start
            )
        ]
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        self.input_width = len(columns)
        # Give the baseline its selected width; its layer sizes depend on that width.
        if settings.architecture == "baseline":
            self.baseline = CostApproximation(input_feature_count=self.input_width)
            return

        # Both pair architectures use the same three projections and role vectors.
        if settings.architecture in {"pair_mlp", "pair_attention"}:
            context_columns = [
                index for index in columns if index >= 2 * EMBEDDING_DIMENSION
            ]
            self.register_buffer(
                "context_columns", torch.tensor(context_columns), persistent=False
            )
            self.word_projection = nn.Linear(EMBEDDING_DIMENSION, settings.token_width)
            self.context_projection = nn.Linear(
                len(context_columns), settings.token_width
            )
            self.roles = nn.Parameter(torch.empty(3, settings.token_width))
            nn.init.normal_(self.roles, std=0.02)
            # Only the attention variant lets the three tokens exchange information.
            if settings.architecture == "pair_attention":
                layer = nn.TransformerEncoderLayer(
                    d_model=settings.token_width,
                    nhead=settings.heads,
                    dim_feedforward=4 * settings.token_width,
                    dropout=settings.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.contextualize = nn.TransformerEncoder(
                    layer, num_layers=settings.blocks, enable_nested_tensor=False
                )
            self.trunk = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(3 * settings.token_width, settings.width),
                nn.GELU(),
                nn.LayerNorm(settings.width),
            )
        else:
            self.trunk = nn.Sequential(
                nn.Linear(self.input_width, settings.width),
                nn.GELU(),
                *[
                    ResidualBlock(settings.width, settings.dropout)
                    for _ in range(settings.blocks)
                ],
                nn.LayerNorm(settings.width),
            )
        # Separate outputs learn move count and reachability from the same hidden
        # values.
        self.distance_head = nn.Linear(settings.width, 1)
        self.reachability_head = nn.Linear(settings.width, 1)

    def forward(self, features: Tensor) -> CostPrediction:
        """Calculate distance and reachability outputs for each supplied pair.

        Args:
            features: Float tensor of shape (examples, COST_FEATURE_COUNT +
                structural_width).
                Base columns follow `COST_FEATURE_SLICES`; appended columns follow the
                graph schema stored with the experiment. No caller-side removal is
                needed.

        Returns:
            `CostPrediction` with one distance and one raw reachability logit per row.
            Distances are learned real values, not guaranteed nonnegative or lower
            bounds
            on the actual route length. Source/target order matters.
        """
        # Apply stored column selection before calling the baseline network.
        if self.settings.architecture == "baseline":
            return self.baseline(features[:, self.columns])
        # Represent source, target, and context separately, then attach their role
        # labels.
        if self.settings.architecture in {"pair_mlp", "pair_attention"}:
            tokens = (
                torch.stack(
                    (
                        self.word_projection(
                            features[:, COST_FEATURE_SLICES["current_embedding"]]
                        ),
                        self.word_projection(
                            features[:, COST_FEATURE_SLICES["target_embedding"]]
                        ),
                        self.context_projection(features[:, self.context_columns]),
                    ),
                    dim=1,
                )
                + self.roles
            )
            # Mix information only among this example's tokens, never across examples.
            if self.settings.architecture == "pair_attention":
                tokens = self.contextualize(tokens)
            state = self.trunk(tokens)
        else:
            state = self.trunk(features[:, self.columns])
        return CostPrediction(
            self.distance_head(state).squeeze(-1),
            self.reachability_head(state).squeeze(-1),
        )


def export_model(model: ExperimentModel, path: Path) -> None:
    """Write a prediction bundle containing model settings and CPU weights.

    Args:
        model: Trained experimental network. Export does not move or modify its
            live parameters or change its training/evaluation mode.
        path: Destination file, usually candidate_model.pt. The parent must exist;
            an existing file is overwritten.

    The bundle records its format version but not the dataset or graph schema.
    Keep the run's identity.json alongside it. Optimizer state is omitted, so this
    bundle cannot resume training; use the complete Lightning checkpoint instead.
    """
    torch.save(
        {
            "format_version": 1,
            "model_settings": model.settings.model_dump(mode="json"),
            "state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
        },
        path,
    )


def load_model(path: Path, device: torch.device) -> ExperimentModel:
    """Reconstruct an exported experimental network and prepare it for prediction.

    Args:
        path: Bundle produced by `export_model`, not a serving-baseline state dict
            or full Lightning checkpoint.
        device: PyTorch device onto which the reconstructed weights are moved.

    Returns:
        The restored `ExperimentModel` in evaluation mode, with dropout disabled.

    Raises:
        ValueError: The saved bundle format version is not supported. Invalid model
            settings or incompatible tensor shapes are also rejected during loading.
    """
    # Read settings first so tensor shapes are reconstructed before weights load.
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["format_version"] != 1:
        raise ValueError("Unsupported experiment model format.")
    model = ExperimentModel(ModelSettings.model_validate(artifact["model_settings"]))
    # Require matching parameter names/shapes, then disable training-only dropout.
    model.load_state_dict(artifact["state_dict"])
    return model.to(device).eval()
