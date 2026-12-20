"""Build hypothesis-driven screening plans with shared data and training settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.search.deep_learn.experiments.queue import ExperimentPlan, Trial
from search_agent.search.deep_learn.models.config import (
    DenseMLPSettings,
    EndpointAttentionSettings,
    EndpointMLPSettings,
    FeatureInputs,
    ModelSettings,
    ResidualMLPSettings,
)
from search_agent.search.deep_learn.training.config import (
    DataSettings,
    ExperimentSettings,
    TrainingSettings,
)
from search_agent.search.deep_learn.training.objectives import ObjectiveSettings


class PlanSettings(BaseSettings):
    """Choose shared settings for building one screening manifest.

    Attributes:
        stage: "language" compares input removal, loss changes, and architectures.
            "structure" compares architectures using prepared graph-feature files.
        dataset: Base tensor dataset path to record in every trial. The file must
            be available on the machine that later executes the manifest.
        output_dir: Suite directory receiving manifest.json and containing each
            named trial's output directory.
        structural_dir: Directory containing local_features.pt and all_features.pt.
            Required for the structure stage. Feature widths come from their schemas.
        epochs: Common maximum number of full training passes for every trial.
        seed: Common model/training random seed. This becomes TrainingSettings.seed.
        split_seed: Common seed for assigning evaluation groups and row shuffling.
            This becomes DataSettings.split_seed, independent of the model seed.
        accelerator: Device family for all trials: cpu, gpu, or automatic choice.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    stage: Literal["language", "structure"]
    dataset: Path
    output_dir: Path
    structural_dir: Path | None = None
    epochs: PositiveInt = 15
    seed: int = 42
    split_seed: int = 42
    accelerator: Literal["auto", "cpu", "gpu"] = "gpu"


def build_plan(settings: PlanSettings) -> ExperimentPlan:
    """Create complete recipes that differ in a small set of explicit choices.

    Args:
        settings: Stage, shared paths, epoch budget, random seeds, and device family.

    Returns:
        An `experiments.ExperimentPlan` with target-embedding grouping and automatic
        test evaluation disabled. Ordinary validation MAE is the selection criterion.
        Equal-distance-group MAE and R² remain diagnostic metrics.

    The structure stage reads sidecar schemas to determine input widths. This
    function does not write a manifest, start training, or evaluate any examples.

    Raises:
        ValueError: Structure-stage feature paths are missing or a generated recipe
            fails validation. Unreadable sidecar files raise their normal file errors.
    """
    # Each entry states its hypothesis and only the settings that differ.
    cases: list[tuple[str, str, ModelSettings, ObjectiveSettings, Path | None]]
    if settings.stage == "language":
        cases = [
            (
                "baseline",
                "Control: existing inputs and SmoothL1 objective",
                DenseMLPSettings(),
                ObjectiveSettings(),
                None,
            ),
            (
                "no-product",
                "Retrain without the embedding product",
                DenseMLPSettings(features=FeatureInputs(language="without_product")),
                ObjectiveSettings(),
                None,
            ),
            (
                "mse",
                "Penalize large distance errors quadratically",
                DenseMLPSettings(),
                ObjectiveSettings(regression="mse"),
                None,
            ),
            (
                "balanced-distance",
                "Emphasize rare distances using training counts",
                DenseMLPSettings(),
                ObjectiveSettings(balance_distances=True),
                None,
            ),
            (
                "distance-only",
                "Measure interference from the reachability objective",
                DenseMLPSettings(),
                ObjectiveSettings(reachability_weight=0.0),
                None,
            ),
            (
                "residual",
                "Use a smaller normalized residual MLP",
                ResidualMLPSettings(),
                ObjectiveSettings(),
                None,
            ),
            (
                "pair-mlp",
                "Project ordered endpoint/context tokens without attention",
                EndpointMLPSettings(),
                ObjectiveSettings(),
                None,
            ),
            (
                "pair-attention",
                "Contextualize the same three tokens with attention",
                EndpointAttentionSettings(),
                ObjectiveSettings(),
                None,
            ),
        ]
    else:
        if settings.structural_dir is None:
            raise ValueError("The structure stage requires --structural-dir.")
        local_width, geometry_width = (
            len(
                torch.load(
                    settings.structural_dir / filename, weights_only=True, mmap=True
                )["schema"]
            )
            for filename in ("local_features.pt", "all_features.pt")
        )
        cases = [
            (
                "ns-local",
                "Add directed degree, component and missing-identity features",
                DenseMLPSettings(
                    features=FeatureInputs(graph_feature_count=local_width)
                ),
                ObjectiveSettings(),
                settings.structural_dir / "local_features.pt",
            ),
            (
                "ns-landmarks",
                "Add directed landmark geometry to local graph statistics",
                DenseMLPSettings(
                    features=FeatureInputs(graph_feature_count=geometry_width)
                ),
                ObjectiveSettings(),
                settings.structural_dir / "all_features.pt",
            ),
            (
                "ns-balanced",
                "Combine graph context with rare-distance weighting",
                DenseMLPSettings(
                    features=FeatureInputs(graph_feature_count=geometry_width)
                ),
                ObjectiveSettings(balance_distances=True),
                settings.structural_dir / "all_features.pt",
            ),
            (
                "ns-residual",
                "Test residual processing of language and graph context",
                ResidualMLPSettings(
                    features=FeatureInputs(graph_feature_count=geometry_width)
                ),
                ObjectiveSettings(),
                settings.structural_dir / "all_features.pt",
            ),
            (
                "ns-pair-mlp",
                "Project language and graph context without attention",
                EndpointMLPSettings(
                    features=FeatureInputs(graph_feature_count=geometry_width)
                ),
                ObjectiveSettings(),
                settings.structural_dir / "all_features.pt",
            ),
            (
                "ns-pair-attention",
                "Contextualize language and graph context with attention",
                EndpointAttentionSettings(
                    features=FeatureInputs(graph_feature_count=geometry_width)
                ),
                ObjectiveSettings(),
                settings.structural_dir / "all_features.pt",
            ),
        ]

    # Validate complete recipes before writing a queue that can start GPU jobs.
    trials = []
    for name, hypothesis, model, objective, structural_path in cases:
        trials.append(
            Trial(
                name=name,
                hypothesis=hypothesis,
                settings=ExperimentSettings(
                    data=DataSettings(
                        path=settings.dataset,
                        split_seed=settings.split_seed,
                        structural_path=structural_path,
                    ),
                    training=TrainingSettings(
                        epochs=settings.epochs,
                        seed=settings.seed,
                        accelerator=settings.accelerator,
                    ),
                    model=model,
                    objective=objective,
                    output_dir=settings.output_dir / name,
                ),
            )
        )
    return ExperimentPlan(
        description=(
            f"{settings.stage.capitalize()} screening on fixed target groups. "
            "Select models using validation MAE. Inspect errors averaged equally across distances and R² as diagnostics. "
            "No automatic test evaluation."
        ),
        output_dir=settings.output_dir,
        trials=tuple(trials),
    )


if __name__ == "__main__":
    # Keep one immutable manifest alongside the queue's logs and result tables.
    plan = build_plan(CliApp.run(PlanSettings))
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = plan.output_dir / "manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    manifest.write_text(plan.model_dump_json(indent=2))
