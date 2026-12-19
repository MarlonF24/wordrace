"""Build hypothesis-driven screening plans with shared data and training settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.search.deep_learn.experiments import ExperimentPlan, Trial
from search_agent.search.deep_learn.models import ModelSettings
from search_agent.search.deep_learn.objectives import ObjectiveSettings
from search_agent.search.deep_learn.training import (
    DataSettings,
    ExperimentSettings,
    TrainingSettings,
)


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
    if settings.stage == "language":
        cases = [
            ("baseline", "Control: existing inputs and SmoothL1 objective", {}, {}),
            (
                "no-product",
                "Retrain without the embedding product",
                {"drop_product": True},
                {},
            ),
            (
                "mse",
                "Penalize large distance errors quadratically",
                {},
                {"regression": "mse"},
            ),
            (
                "balanced-distance",
                "Emphasize rare distances using training counts",
                {},
                {"balance_distances": True},
            ),
            (
                "distance-only",
                "Measure interference from the reachability objective",
                {},
                {"reachability_weight": 0.0},
            ),
            (
                "residual",
                "Use a smaller normalized residual MLP",
                {"architecture": "residual"},
                {},
            ),
            (
                "pair-mlp",
                "Project ordered endpoint/context tokens without attention",
                {"architecture": "pair_mlp"},
                {},
            ),
            (
                "pair-attention",
                "Contextualize the same three tokens with attention",
                {"architecture": "pair_attention"},
                {},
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
                {"structural_width": local_width},
                {},
            ),
            (
                "ns-landmarks",
                "Add directed landmark geometry to local graph statistics",
                {"structural_width": geometry_width},
                {},
            ),
            (
                "ns-balanced",
                "Combine graph context with rare-distance weighting",
                {"structural_width": geometry_width},
                {"balance_distances": True},
            ),
            (
                "ns-residual",
                "Test residual processing of language and graph context",
                {"structural_width": geometry_width, "architecture": "residual"},
                {},
            ),
            (
                "ns-pair-mlp",
                "Project language and graph context without attention",
                {"structural_width": geometry_width, "architecture": "pair_mlp"},
                {},
            ),
            (
                "ns-pair-attention",
                "Contextualize language and graph context with attention",
                {"structural_width": geometry_width, "architecture": "pair_attention"},
                {},
            ),
        ]

    # Validate complete recipes before writing a queue that can start GPU jobs.
    trials = []
    for name, hypothesis, model_overrides, objective_overrides in cases:
        model = ModelSettings.model_validate(model_overrides)
        structural_path = None
        if settings.structural_dir is not None and model.structural_width:
            filename = "local_features.pt" if name == "ns-local" else "all_features.pt"
            structural_path = settings.structural_dir / filename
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
                    objective=ObjectiveSettings.model_validate(objective_overrides),
                    output_dir=settings.output_dir / name,
                ),
            )
        )
    return ExperimentPlan(
        description=(
            f"{settings.stage.capitalize()} screening on fixed target groups. "
            "Select on validation MAE; inspect macro MAE and R² as diagnostics. "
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
