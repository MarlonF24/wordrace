"""Configurable distance models with a shared ordered-pair input contract.

The baseline preserves the existing MLP. Pair models project source, target,
and game/interaction features into three tokens. Role embeddings distinguish
source from target; attention never mixes examples or candidate batches.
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
    """Select architecture and preprocessing; structural inputs are optional.

    Structural values are appended after the established language/constraint
    columns. Their schema is recorded separately in the experiment identity.
    Pair MLP and attention models receive identical projected inputs.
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
        if self.token_width % self.heads:
            raise ValueError("token_width must be divisible by heads.")
        if self.drop_language and self.architecture in {"pair_mlp", "pair_attention"}:
            raise ValueError("Pair architectures require the language embeddings.")
        return self


class ResidualBlock(nn.Module):
    """Apply a normalized two-layer update while preserving the original state."""

    def __init__(self, width: int, dropout: float) -> None:
        """Configure the hidden width and training-only dropout probability."""
        super().__init__()
        self.update = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, state: Tensor) -> Tensor:
        """Add the learned update to each independent example."""
        return state + self.update(state)


class ExperimentModel(nn.Module):
    """Predict distance and reachability with explicit feature selection.

    Inputs remain ordered feature rows. Architecture selection changes how rows
    are processed, not their labels or the available information. Structural
    features must follow the sidecar schema in the dataset identity.
    """

    columns: Tensor
    context_columns: Tensor

    def __init__(self, settings: ModelSettings) -> None:
        """Build the selected network and derive its input groups once."""
        super().__init__()
        self.settings = settings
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
        self.distance_head = nn.Linear(settings.width, 1)
        self.reachability_head = nn.Linear(settings.width, 1)

    def forward(self, features: Tensor) -> CostPrediction:
        """Return ordered-pair distance and a raw reachability logit per row."""
        if self.settings.architecture == "baseline":
            return self.baseline(features[:, self.columns])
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
    """Save a self-describing CPU inference artifact, independent of Lightning."""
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
    """Load a versioned experiment artifact using its saved architecture settings."""
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["format_version"] != 1:
        raise ValueError("Unsupported experiment model format.")
    model = ExperimentModel(ModelSettings.model_validate(artifact["model_settings"]))
    model.load_state_dict(artifact["state_dict"])
    return model.to(device).eval()
