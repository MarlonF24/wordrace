"""Execute one typed neural/classical recipe in an isolated worker process."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from ..evaluation.search_evaluation import (
    EvaluationCandidate,
)
from ..features.graph.lookup import (
    GraphFeatureSettings,
)
from ..models.classical import CLASSICAL_MODEL_FILENAME
from .classical import (
    ClassicalModelTrainingSettings,
    fit_classical_model,
)
from .config import (
    ExperimentSettings,
)
from .runner import (
    run,
)


class FitRecipe(BaseModel):
    """Record one controlled comparison and the input preparation needed for inference."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    hypothesis: str
    """Specific question this fit answers."""
    settings: ExperimentSettings | ClassicalModelTrainingSettings
    """Validated neural or classical training settings."""
    features: GraphFeatureSettings | None
    """Shared graph layout, or None without graph measurements."""

    def confirmation(self, directory: Path, seed: int, epochs: int) -> FitRecipe:
        """Retain data/features while changing the independent fit seed and training budget."""
        match self.settings:
            case ExperimentSettings() as settings:
                updated = settings.model_copy(
                    update={
                        "output_dir": directory,
                        "training": settings.training.model_copy(
                            update={"epochs": epochs, "patience": 8, "seed": seed}
                        ),
                    }
                )
            case ClassicalModelTrainingSettings() as settings:
                updated = settings.model_copy(
                    update={"output_dir": directory, "seed": seed}
                )
        return self.model_copy(update={"settings": updated})


def fit(recipe: FitRecipe) -> None:
    """Resume a neural fit or execute a classical fit, then write checked inference metadata."""
    settings = recipe.settings
    complete = settings.output_dir / "complete.json"
    if complete.exists():
        return

    # Neural checkpoints retain optimizer state. Classical fits write artifacts after fitting.
    match settings:
        case ExperimentSettings():
            checkpoint = settings.output_dir / "checkpoints/last.ckpt"
            if checkpoint.exists():
                settings = settings.model_copy(update={"checkpoint": checkpoint})
            run(settings)
            language = settings.model.features.language
            weights = Path("candidate_model.pt")
        case ClassicalModelTrainingSettings():
            fit_classical_model(settings)
            language, weights = settings.language, Path(CLASSICAL_MODEL_FILENAME)

    # Every evaluator and serving exporter consumes the same explicit artifact reference.
    candidate = EvaluationCandidate(
        directory=settings.output_dir,
        features=recipe.features,
        language=language,
        weights=weights,
    )
    (settings.output_dir / "inference.json").write_text(
        candidate.model_dump_json(indent=2)
    )
    complete.write_text(recipe.model_dump_json(indent=2))


class FitWorkerSettings(BaseSettings):
    """Locate the frozen FitRecipe JSON executed by this worker."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    recipe: Path
    """JSON file containing the frozen FitRecipe executed by this worker."""


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    request = CliApp.run(FitWorkerSettings)
    fit(FitRecipe.model_validate_json(request.recipe.read_text()))
