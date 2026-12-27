"""Train and assess the model suite from an identified graph and stored word vectors.

A shared-background teacher is fitted on direction-aware examples first.
Its frozen predictions collect search examples for the larger training dataset.
The seven target-neighborhood candidates then use that dataset's common labels,
target partitions, and feature tables. Validation selects candidates before
independent assessment on fresh targets and held-out rule combinations.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from pydantic import PositiveInt, StringConstraints
from pydantic_settings import CliApp, SettingsConfigDict
from search_agent.logger import logger
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    freeze_json,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples import (
    RouteDataSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.comparison import (
    Settings as ComparisonSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.comparison import (
    launch as launch_comparison,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.data import (
    WorkerSettings,
    prepare_backgrounds,
    prepare_data,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    GraphFeatureSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    FeatureInputs,
    ResidualMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    DataSettings,
    ExperimentSettings,
    TrainingSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.fit import (
    FitRecipe,
    fit,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.objectives import (
    ObjectiveSettings,
)


class Settings(WorkerSettings):
    """Locate immutable inputs and bound resources for the complete training suite."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    inputs: Path
    """Directory with resources/graph and resources/vertex_embeddings.npy.
    Background indices are prepared beneath inputs/data."""
    source_revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    """Full Git commit identifying the executed source snapshot."""
    landmarks: PositiveInt = 32
    """Shared background-reference count used throughout the suite."""
    minimum_free_gib: PositiveInt = 32
    """Required free disk space before preparing another stage."""


def require_disk_space(settings: Settings) -> None:
    """Stop before another stage when free storage falls below the reserved allowance."""
    if shutil.disk_usage(settings.root).free < settings.minimum_free_gib * 1024**3:
        raise RuntimeError(
            "Insufficient free disk space for the next experiment stage."
        )


def record_phase(settings: Settings, phase: str) -> None:
    """Publish the stage being entered without implying that it has completed."""
    record = {
        "phase": phase,
        "source_revision": settings.source_revision,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    temporary = settings.root / ".status.json.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(settings.root / "status.json")
    logger.info("Training phase: %s", phase)


def teacher_recipe(settings: Settings, bootstrap: Path) -> FitRecipe:
    """Describe the shared-background teacher with the current layout and configured budget."""
    features = GraphFeatureSettings(landmarks=settings.landmarks, filtered_local=False)
    return FitRecipe(
        hypothesis="Use shared graph geometry to guide collection of search-frontier examples.",
        features=features,
        settings=ExperimentSettings(
            data=DataSettings(
                path=bootstrap / "data/training/dataset.pt",
                examples_path=bootstrap / "data/training/examples.pt",
                structural_path=bootstrap / "data/training" / features.dataset_filename,
                split_seed=4139,
                validation_fraction=0.125,
                test_fraction=0.125,
                batch_size=1024,
            ),
            model=ResidualMLPSettings(
                features=FeatureInputs(
                    language=False, graph_feature_count=features.column_count
                ),
                width=128,
                blocks=1,
            ),
            objective=ObjectiveSettings(balance_reachability=True),
            training=TrainingSettings(
                epochs=64, patience=8, learning_rate=3e-4, accelerator="gpu", seed=42
            ),
            output_dir=bootstrap / "teacher",
        ),
    )


def launch(settings: Settings) -> None:
    """Train the teacher, collect search examples, and compare the seven model recipes."""
    settings.root.mkdir(parents=True, exist_ok=True)
    freeze_json(
        settings.root / "suite-settings.json", settings.model_dump_json(indent=2)
    )
    record_phase(settings, "backgrounds")
    prepare_backgrounds(settings.inputs, settings.landmarks)
    # Fit the teacher on separate targets before using it to collect search examples.
    bootstrap = settings.root / "bootstrap"
    bootstrap_data = RouteDataSettings(
        graph_dir=settings.inputs / "resources/graph",
        embeddings=settings.inputs / "resources/vertex_embeddings.npy",
        background_dir=settings.inputs / "data",
        output_dir=bootstrap / "data",
        landmarks=settings.landmarks,
        include_relation_histograms=True,
        goals=128,
        rows_per_goal=64,
        mixed_training_families=32,
        heldout_families=8,
        seed=4139,
    )
    record_phase(settings, "bootstrap-labels")
    prepare_data(
        settings.model_copy(update={"root": bootstrap}),
        bootstrap_data,
        settings.minimum_free_gib,
    )
    recipe = teacher_recipe(settings, bootstrap)
    freeze_json(bootstrap / "teacher-recipe.json", recipe.model_dump_json(indent=2))
    record_phase(settings, "teacher-fit")
    fit(recipe)

    # Keep the teacher's targets separate from those used to fit and assess candidates.
    production = settings.root / "production"
    record_phase(settings, "production-labels")
    prepare_data(
        settings.model_copy(update={"root": production}),
        bootstrap_data.model_copy(
            update={
                "output_dir": production / "data",
                "goals": 512,
                "rows_per_goal": 32,
                "mixed_training_families": 256,
                "heldout_families": 16,
                "teacher_model": bootstrap / "teacher/candidate_model.pt",
                "traced_targets_per_rule": 16,
                "exclude_goals": bootstrap / "data/goals.npy",
            }
        ),
        settings.minimum_free_gib,
    )

    # Select candidates on validation evidence before assessing fresh rules and targets.
    require_disk_space(settings)
    record_phase(settings, "target-neighborhood-suite")
    launch_comparison(
        ComparisonSettings(
            root=settings.root / "comparison",
            dataset=production / "data",
            inputs=settings.inputs,
            workers=settings.workers,
            reserve_memory_mib=settings.reserve_memory_mib,
            worker_memory_mib=settings.worker_memory_mib,
            landmarks=settings.landmarks,
        )
    )
    (settings.root / "complete.json").write_text(
        json.dumps({"source_revision": settings.source_revision}) + "\n"
    )
    record_phase(settings, "complete")


if __name__ == "__main__":
    launch(CliApp.run(Settings))
