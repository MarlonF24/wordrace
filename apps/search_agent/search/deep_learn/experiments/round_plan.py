"""Define reproducible budgets and matched hypotheses for the profile experiment round."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

from search_agent.search.deep_learn.experiments.queue import ExperimentPlan, Trial
from search_agent.search.deep_learn.models.config import (
    DenseMLPSettings,
    EndpointAttentionSettings,
    EndpointMLPSettings,
    EndpointProjection,
    FeatureInputs,
    ModelSettings,
    ResidualMLPSettings,
)
from search_agent.search.deep_learn.training.config import (
    DataSettings,
    ExperimentSettings,
    TrainingSettings,
)
from search_agent.search.deep_learn.training.objectives import (
    DISTANCE_BIN_MAX,
    ObjectiveSettings,
)

# Screen with the first seed, confirm both, and export the first seed after selection.
TRAINING_SEEDS = (42, 84)


class RoundSettings(BaseSettings):
    """Set budgets for one complete, resumable experiment round.

    Attributes:
        root: Directory containing data/, resources/graph and resources/vertex_embeddings.npy.
            Preparation must finish successfully before this command starts.
        screening_epochs: Maximum passes through training rows for each initial model.
        confirmation_epochs: Maximum passes for each shortlisted family and training seed.
        validation_cases_per_cohort: Cases per profile for each of random sources,
            distance-stratified sources and actual legal-next-move sources.
        test_cases_per_cohort: Corresponding final-test query count. Case identities
            come only from the fixed held-out partition.
        accelerator: CPU for small end-to-end checks. GPU for server training.
        tree_iterations: Maximum boosting rounds for each tree control.
        route_budgets: Equal maximum neighbour inspections used by bounded candidates.
        query_seconds: Soft per-query wall-time limit, checked between expansions.
        reachability_penalty: Maximum additional move units for the second scoring
            policy. Every model is compared with distance alone and with this
            value multiplied by its estimated probability of unreachability.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    root: Path
    screening_epochs: PositiveInt = 20
    confirmation_epochs: PositiveInt = 40
    validation_cases_per_cohort: PositiveInt = 8
    test_cases_per_cohort: PositiveInt = 24
    accelerator: Literal["cpu", "gpu"] = "gpu"
    tree_iterations: PositiveInt = 250
    route_budgets: tuple[PositiveInt, ...] = Field(default=(100, 500), min_length=1)
    query_seconds: PositiveFloat = 2.0
    reachability_penalty: NonNegativeFloat = 3.0


def freeze_json(path: Path, value: str) -> None:
    """Write a decision once, rejecting a different recipe on subsequent attempts."""
    if path.exists() and json.loads(path.read_text()) != json.loads(value):
        raise ValueError(f"Refusing to change the frozen experiment record: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


def screening_plan(settings: RoundSettings) -> ExperimentPlan:
    """Create training recipes that compare graph inputs, model architecture and training losses.

    Recipes share the same examples and evaluation partitions. Each hypothesis
    states which inputs, architecture or loss settings differ from the controls.
    The returned plan can be saved and executed by experiments.execute.
    """
    root, data = settings.root, settings.root / "data"
    inputs = json.loads((data / "inputs.json").read_text())
    shared = DataSettings(
        path=data / "dataset.pt",
        examples_path=data / "examples.pt",
        graph_revision=inputs["edges_sha256"],
        embeddings_revision=f"cache:{inputs['embeddings_sha256']}; encoder unrecorded",
        split_seed=2027,
    )
    # Read each file's declared column count once before constructing typed recipes.
    local_width, prefix_width, full_width, random_width = (
        len(torch.load(data / filename, weights_only=True, mmap=True)["schema"])
        for filename in (
            "structure_local.pt",
            "structure8.pt",
            "structure_full.pt",
            "structure_random.pt",
        )
    )

    # Keep one baseline recipe and change only the named input/architecture/loss choices.
    cases: list[tuple[str, str, str | None, ModelSettings, ObjectiveSettings]] = [
        (
            "language-baseline",
            "Serving-size language model on representative rules",
            None,
            DenseMLPSettings(),
            ObjectiveSettings(),
        ),
        (
            "language-pair",
            "Compact language-only control",
            None,
            EndpointMLPSettings(),
            ObjectiveSettings(),
        ),
        (
            "local-pair",
            "Degree and component information under the exact game rules",
            "structure_local.pt",
            EndpointMLPSettings(
                features=FeatureInputs(graph_feature_count=local_width)
            ),
            ObjectiveSettings(),
        ),
        (
            "spread8-pair",
            "Eight distributed landmarks under the exact game rules",
            "structure8.pt",
            EndpointMLPSettings(
                features=FeatureInputs(graph_feature_count=prefix_width)
            ),
            ObjectiveSettings(),
        ),
        (
            "spread32-pair",
            "Increase the same landmark prefix from eight to 32",
            "structure_full.pt",
            EndpointMLPSettings(features=FeatureInputs(graph_feature_count=full_width)),
            ObjectiveSettings(),
        ),
        (
            "random32-pair",
            "Compare random and distributed selection at matched count",
            "structure_random.pt",
            EndpointMLPSettings(
                features=FeatureInputs(graph_feature_count=random_width)
            ),
            ObjectiveSettings(),
        ),
        (
            "spread32-attention",
            "Attention with all network measurements in shared context",
            "structure_full.pt",
            EndpointAttentionSettings(
                features=FeatureInputs(graph_feature_count=full_width)
            ),
            ObjectiveSettings(),
        ),
        (
            "spread32-endpoint-attention",
            "Contextualize each word together with its own network properties",
            "structure_full.pt",
            EndpointAttentionSettings(
                features=FeatureInputs(graph_feature_count=full_width),
                endpoint=EndpointProjection(include_graph=True),
            ),
            ObjectiveSettings(),
        ),
        (
            "spread32-directed-attention",
            "Separate source/goal projections for directed navigation",
            "structure_full.pt",
            EndpointAttentionSettings(
                features=FeatureInputs(graph_feature_count=full_width),
                endpoint=EndpointProjection(include_graph=True, shared_weights=False),
            ),
            ObjectiveSettings(),
        ),
        (
            "spread32-ranked-pair",
            "Add legal-next-move ranking to calibrated distance prediction",
            "structure_full.pt",
            EndpointMLPSettings(features=FeatureInputs(graph_feature_count=full_width)),
            ObjectiveSettings(ranking_weight=0.25),
        ),
        (
            "spread32-ranked-attention",
            "Combine endpoint attention and legal-move supervision",
            "structure_full.pt",
            EndpointAttentionSettings(
                features=FeatureInputs(graph_feature_count=full_width),
                endpoint=EndpointProjection(include_graph=True),
            ),
            ObjectiveSettings(ranking_weight=0.25),
        ),
        (
            "spread32-categorical-pair",
            "Predict a distribution over route lengths instead of only a scalar",
            "structure_full.pt",
            EndpointMLPSettings(
                features=FeatureInputs(graph_feature_count=full_width),
                distance_categories=DISTANCE_BIN_MAX + 1,
            ),
            ObjectiveSettings(
                regression_weight=0.25, distance_classification_weight=1.0
            ),
        ),
        (
            "spread32-no-language",
            "Measure graph-only performance without any language inputs",
            "structure_full.pt",
            ResidualMLPSettings(
                features=FeatureInputs(language="none", graph_feature_count=full_width)
            ),
            ObjectiveSettings(),
        ),
    ]
    trials = []
    for name, hypothesis, filename, model, objective in cases:
        path = data / filename if filename else None
        trials.append(
            Trial(
                name=name,
                hypothesis=hypothesis,
                settings=ExperimentSettings(
                    data=shared.model_copy(update={"structural_path": path}),
                    model=model,
                    objective=objective,
                    training=TrainingSettings(
                        epochs=settings.screening_epochs,
                        patience=6,
                        seed=TRAINING_SEEDS[0],
                        accelerator=settings.accelerator,
                    ),
                    output_dir=root / "screening" / name,
                ),
            )
        )
    return ExperimentPlan(
        description="Screen models on matched representative data using validation searches and distance error. Keep test targets unused.",
        output_dir=root / "screening",
        trials=tuple(trials),
    )
