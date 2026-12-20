"""Construct supported neural families and serialize portable prediction bundles.

All families return CostPrediction and record ModelSettings with their tensors.
Adding an architecture requires one model implementation and one constructor entry.
Training, metrics and search evaluation consume the same prediction result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, assert_never

import torch
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from search_agent.search.deep_learn.features.schema import InputSchema
from search_agent.search.deep_learn.models.config import (
    DenseMLPSettings,
    EndpointAttentionSettings,
    EndpointMLPSettings,
    IQESettings,
    ModelSettings,
    ResidualMLPSettings,
)
from search_agent.search.deep_learn.models.dense import DenseDistanceModel
from search_agent.search.deep_learn.models.endpoint import EndpointDistanceModel
from search_agent.search.deep_learn.models.legacy import LegacyModelSettings
from search_agent.search.deep_learn.models.outputs import InferenceModel
from search_agent.search.deep_learn.models.quasimetric import IQEDistanceModel
from search_agent.search.deep_learn.models.residual import ResidualDistanceModel

type NeuralModel = (
    DenseDistanceModel
    | ResidualDistanceModel
    | EndpointDistanceModel
    | IQEDistanceModel
)


def build_model(settings: ModelSettings) -> NeuralModel:
    """Construct the family selected by validated settings, without loading weights."""
    # Match the checked settings type so adding a family is visible to the type checker.
    match settings:
        case DenseMLPSettings():
            return DenseDistanceModel(settings)
        case ResidualMLPSettings():
            return ResidualDistanceModel(settings)
        case EndpointMLPSettings() | EndpointAttentionSettings():
            return EndpointDistanceModel(settings)
        case IQESettings():
            return IQEDistanceModel(settings)
        case _:
            assert_never(settings)


class NeuralArtifact(BaseModel):
    """Store current model settings, input meaning and trained tensors together.

    Attributes:
        format_version: Version of this artifact's field definitions.
        model_settings: Family-specific settings needed to reconstruct the layers.
        input_schema: Meaning and order of all columns supplied during training.
        state_dict: PyTorch parameter names and tensors, using PyTorch's own format.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    format_version: Literal[2] = 2
    model_settings: ModelSettings
    input_schema: InputSchema
    state_dict: dict[str, torch.Tensor]


class LegacyNeuralArtifact(BaseModel):
    """Read version-1 weights whose input schema remains in the run's identity.json.

    Attributes:
        format_version: Identifies the archived metadata schema.
        model_settings: Flat settings validated by LegacyModelSettings.
        state_dict: Parameter names and trained tensors in the original network layout.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    format_version: Literal[1]
    model_settings: LegacyModelSettings
    state_dict: dict[str, torch.Tensor]


_ARTIFACTS = TypeAdapter(
    Annotated[
        NeuralArtifact | LegacyNeuralArtifact, Field(discriminator="format_version")
    ]
)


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
        path: Bundle produced by `export_model`, or the original dense network's
            plain state dictionary. Full Lightning checkpoints belong to training.
        device: PyTorch device onto which the reconstructed weights are moved.
        expected_graph_columns: When supplied, require the same ordered names as
            the serving inputs. Version-1 artifacts require independent provenance
            checks because they predate embedded input schemas.

    Returns:
        The restored neural model in evaluation mode, with dropout disabled.

    Raises:
        ValueError: The saved bundle format version is not supported. Invalid model
            settings or incompatible tensor shapes are also rejected during loading.
    """
    # Read settings first so tensor shapes are reconstructed before weights load.
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    # Original serving weights contain tensors alone. Their established dense
    # architecture and base input layout are fixed by that artifact format.
    if "format_version" not in artifact:
        if expected_graph_columns:
            raise ValueError("The original dense weights do not consume graph inputs.")
        model = DenseDistanceModel(DenseMLPSettings())
        model.baseline.load_state_dict(artifact)
        return model.to(device).eval()

    # Pydantic dispatches file versions and rejects missing or misspelled metadata.
    saved = _ARTIFACTS.validate_python(artifact)
    match saved:
        case NeuralArtifact():
            settings = saved.model_settings
            saved.input_schema.require_layout(settings.features.graph_feature_count)
            if (
                expected_graph_columns is not None
                and saved.input_schema.graph_columns != expected_graph_columns
            ):
                raise ValueError(
                    "The model and serving manifest specify different graph columns."
                )
        case LegacyNeuralArtifact():
            settings = saved.model_settings.to_current()
            if (
                expected_graph_columns is not None
                and len(expected_graph_columns) != settings.features.graph_feature_count
            ):
                raise ValueError(
                    "The serving manifest does not describe the model's graph inputs."
                )
        case _:
            assert_never(saved)
    model = build_model(settings)

    # Require matching parameter names/shapes, then disable training-only dropout.
    model.load_state_dict(saved.state_dict)
    return model.to(device).eval()


def load_inference(
    path: Path, device: torch.device, *, expected_graph_columns: tuple[str, ...] = ()
) -> InferenceModel:
    """Load one neural or classical artifact and check its graph-column meanings.

    Classical estimators execute on the CPU. Their saved feature selection tells
    serving whether language vectors must be gathered. No alternate model is tried
    when a file fails validation.
    """
    from search_agent.search.deep_learn.models.config import FeatureInputs
    from search_agent.search.deep_learn.models.outputs import InferenceModel

    # Classical artifacts retain their own input columns and semantic graph schema.
    if path.suffix == ".joblib":
        from search_agent.search.deep_learn.models.trees import TreeBundle

        if device.type != "cpu":
            raise ValueError("Classical models require CPU inference.")
        model = TreeBundle.load(path)
        if model.graph_columns != expected_graph_columns:
            raise ValueError(
                "Classical model graph columns differ from prepared inputs."
            )
        from search_agent.search.deep_learn.features.language import (
            COST_FEATURE_SLICES,
            FeatureGroup,
        )

        language = bool(
            (model.columns < COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start).any()
        )
        return InferenceModel(
            model,
            FeatureInputs(
                language="all" if language else "none",
                graph_feature_count=model.structural_width,
            ),
            device,
            None,
        )

    # Neural reconstruction remains owned by the versioned tensor artifact loader.
    neural = load_model(path, device, expected_graph_columns=expected_graph_columns)
    return InferenceModel(
        neural,
        neural.settings.features,
        device,
        sum(parameter.numel() for parameter in neural.parameters()),
    )
