"""Construct supported neural families and serialize portable prediction bundles.

All families return CostPredictionBatch and record ModelSettings with their tensors.
Adding an architecture requires one model implementation and one constructor entry.
Training, metrics and search evaluation consume the same prediction result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, assert_never

import torch
from pydantic import BaseModel, ConfigDict
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    InputSchema,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.common import (
    CostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    DenseMLPSettings,
    EndpointAttentionSettings,
    EndpointMLPSettings,
    IQESettings,
    ModelSettings,
    ResidualMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.dense import (
    DenseCostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.endpoint import (
    EndpointCostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.quasimetric import (
    IQECostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.residual import (
    ResidualCostModel,
)

type NeuralModel = DenseCostModel | ResidualCostModel | EndpointCostModel | IQECostModel
"""Supported neural cost-model implementations accepted by artifact export and loading."""


def build_model(settings: ModelSettings) -> NeuralModel:
    """Construct the family selected by validated settings, without loading weights."""
    # Match the checked settings type so adding a family is visible to the type checker.
    match settings:
        case DenseMLPSettings():
            return DenseCostModel(settings)
        case ResidualMLPSettings():
            return ResidualCostModel(settings)
        case EndpointMLPSettings() | EndpointAttentionSettings():
            return EndpointCostModel(settings)
        case IQESettings():
            return IQECostModel(settings)
        case _:
            assert_never(settings)


class NeuralArtifact(BaseModel):
    """Store current model settings, input meaning and trained tensors together."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    format_version: Literal[5] = 5
    """Version of this artifact's field definitions."""
    model_settings: ModelSettings
    """Family-specific settings needed to reconstruct the layers."""
    input_schema: InputSchema
    """Meaning and order of all columns supplied during training."""
    state_dict: dict[str, torch.Tensor]
    """PyTorch parameter names and tensors, using PyTorch's own format."""


def export_model(
    model: NeuralModel, path: Path, *, graph_columns: tuple[str, ...] = ()
) -> None:
    """Write a prediction bundle containing model settings and CPU weights.

    Args:
        model: Trained experimental network. Export does not move or modify its
            live parameters or change its training/evaluation mode.
        path: Destination file, usually candidate_model.pt. The parent must exist.
            An existing file is overwritten.

        graph_columns: Ordered names from the training dataset's graph sidecar.
            Required when the model consumes graph measurements.

    The bundle records input meaning and order. The run's identity.json additionally
    identifies the training data. Optimizer state is omitted. Resume training from
    the complete Lightning checkpoint.
    """
    # Reject incomplete feature descriptions before writing a reusable artifact.
    schema = InputSchema(graph_columns=graph_columns)
    schema.require_layout(model.settings.features.graph_feature_count)
    artifact = NeuralArtifact(
        model_settings=model.settings,
        input_schema=schema,
        state_dict={
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    )
    torch.save(artifact.model_dump(), path)


def load_model(
    path: Path,
    device: torch.device,
    *,
    expected_graph_columns: tuple[str, ...] | None = None,
) -> NeuralModel:
    """Reconstruct an exported experimental network and prepare it for prediction.

    Args:
        path: Current bundle produced by `export_model`. Full Lightning
            checkpoints belong to training. Earlier layouts require their frozen source.
        device: PyTorch device onto which the reconstructed weights are moved.
        expected_graph_columns: When supplied, require the same ordered names as
            the serving inputs. Matching widths alone cannot establish input meaning.

    Returns:
        The restored neural model in evaluation mode, with dropout disabled.

    Raises:
        ValueError: The saved bundle format version is not supported. Invalid model
            settings or incompatible tensor shapes are also rejected during loading.
    """
    # Read settings first so tensor shapes are reconstructed before weights load.
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    # Pydantic validates the declared format version and all required model metadata.
    saved = NeuralArtifact.model_validate(artifact)
    settings = saved.model_settings
    saved.input_schema.require_layout(settings.features.graph_feature_count)
    if (
        expected_graph_columns is not None
        and saved.input_schema.graph_columns != expected_graph_columns
    ):
        raise ValueError(
            "The model and serving manifest specify different graph columns."
        )
    model = build_model(settings)

    # Require matching parameter names/shapes, then disable training-only dropout.
    model.load_state_dict(saved.state_dict)
    return model.to(device).eval()


def load_inference(
    path: Path, device: torch.device, *, expected_graph_columns: tuple[str, ...] = ()
) -> CostModel:
    """Load one neural or classical artifact and check its graph-column meanings.

    Classical estimators execute on the CPU. Their saved feature selection tells
    serving whether language vectors must be gathered. No alternate model is tried
    when a file fails validation.
    """
    # Classical artifacts retain their own input columns and semantic graph schema.
    if path.suffix == ".joblib":
        from search_agent.search.generalised_search.scoring.heuristic.learned.models.trees import (
            TreeBundle,
        )

        if device.type != "cpu":
            raise ValueError("Classical models require CPU inference.")
        model = TreeBundle.load(path)
        if model.graph_columns != expected_graph_columns:
            raise ValueError(
                "Classical model graph columns differ from prepared inputs."
            )
        return model

    # Neural reconstruction remains owned by the versioned tensor artifact loader.
    return load_model(path, device, expected_graph_columns=expected_graph_columns)
