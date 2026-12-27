"""Connect model outputs and losses to the Lightning training lifecycle.

Checkpoint identity checks protect the dataset, column layout and partitions.
Model construction is delegated to models.bundles and input preparation to data.loaders."""

from __future__ import annotations

from typing import Literal

import torch
from lightning import LightningModule
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from pydantic import BaseModel, field_validator
from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
    build_model,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    MODEL_SETTINGS,
    ModelSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    CostPredictionBatch,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    ExperimentIdentity,
    TrainingSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.metrics import (
    CostMetrics,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.objectives import (
    CostObjective,
    ObjectiveSettings,
    legal_move_ranking_loss,
)
from torch import Tensor

type TensorBatch = tuple[Tensor, ...]


class CheckpointSettings(BaseModel):
    """Validate the project-specific metadata stored by Lightning.

    Attributes:
        recipe: Optimization and execution settings used for the saved training run.
        identity: Dataset hashes, column names and partition settings.
        model_settings: Current family settings validated by the architecture discriminator.
        model_settings_version: Version of the model settings saved in this checkpoint.
        objective: Rules combining cost and reachability errors during training.
    """

    recipe: TrainingSettings
    identity: ExperimentIdentity
    model_settings: ModelSettings
    model_settings_version: Literal[4] = 4
    objective: ObjectiveSettings

    @field_validator("model_settings", mode="before")
    @classmethod
    def parse_model_settings(cls, value: object) -> ModelSettings:
        """Validate the model settings saved in current checkpoint metadata."""
        return MODEL_SETTINGS.validate_python(value)


class CostTask(LightningModule):
    """Connect a configured model and loss to Lightning's training lifecycle.

    Attributes:
        recipe: Optimizer, epoch, device, and randomness settings.
        identity: Dataset hashes, input-column names, and partition settings checked
            when a full checkpoint is loaded.
        model_settings: Settings used to build `model`.
        objective_settings: Settings used to build `loss`.
        model: `models.bundles.NeuralModel` producing cost and reachability outputs.
        loss: `objectives.CostObjective` combining the two training errors.
        validation_metrics: Accumulated statistics for choosing a checkpoint.
        test_metrics: Separate statistics for final assessment. These do not select
            the checkpoint.
    """

    def __init__(
        self,
        recipe: TrainingSettings,
        identity: ExperimentIdentity,
        model_settings: ModelSettings,
        objective: ObjectiveSettings,
        weights: Tensor,
    ) -> None:
        """Construct the network, loss, and separate validation/test metric states.

        Args:
            recipe: Optimization recipe recorded in each checkpoint.
            identity: Exact inputs and partitions that the checkpoint must match.
            model_settings: Validated settings for the selected neural family.
            objective: Validated rules for combining the training errors.
            weights: Fixed weight for each cost group, computed by
                objectives.cost_group_weights using training labels only.
        """
        super().__init__()
        self.model_settings, self.objective_settings = model_settings, objective
        self.save_hyperparameters(
            CheckpointSettings(
                recipe=recipe,
                identity=identity,
                model_settings=model_settings,
                objective=objective,
            ).model_dump(mode="json")
        )
        self.recipe, self.identity = recipe, identity
        self.model = build_model(model_settings)
        self.loss = CostObjective(objective, weights)
        self.validation_metrics, self.test_metrics = CostMetrics(), CostMetrics()

    def forward(self, features: Tensor) -> CostPredictionBatch:
        """Predict one cost and reachability logit for each input row.

        Args:
            features: Base columns in `COST_FEATURE_SLICES` order, followed by any graph
                columns in `ExperimentIdentity.structural_schema` order. Feature-removal
                settings are applied inside the model, not by the caller.

        Returns:
            `CostPredictionBatch`, with both vectors aligned to the input rows.
        """
        return self.model(features)

    def training_step(self, batch: TensorBatch, batch_idx: int) -> Tensor:
        """Calculate a differentiable training loss for Lightning to optimize.

        Args:
            batch: Feature matrix and aligned cost labels for training rows.
            batch_idx: Zero-based batch number supplied by Lightning. Unused here.

        Returns:
            The combined scalar cost/reachability loss. Lightning performs the
            backward pass and optimizer update after this method returns.

        Raises:
            FloatingPointError: The loss is NaN or infinite.
        """
        features, labels = batch[:2]
        prediction = self(features)
        loss = self.loss(prediction, labels)
        # Compare actual neighbouring states without replacing globally calibrated costs.
        if self.objective_settings.ranking_weight:
            if len(batch) != 4:
                raise ValueError(
                    "Ranking training requires partner features and labels."
                )
            partner = self(batch[2])
            ranking = legal_move_ranking_loss(
                prediction.cost,
                labels,
                partner.cost,
                batch[3],
                self.objective_settings.ranking_margin,
            )
            loss = loss + self.objective_settings.ranking_weight * ranking
            self.log(
                "train/ranking_loss",
                ranking,
                batch_size=len(labels),
                on_epoch=True,
                on_step=False,
            )
        if not torch.isfinite(loss):
            raise FloatingPointError("The training loss is not finite.")
        self.log(
            "train/loss", loss, batch_size=len(labels), on_epoch=True, on_step=False
        )
        return loss

    def validation_step(self, batch: TensorBatch, batch_idx: int) -> None:
        """Add one validation batch to metrics without updating model weights.

        Args:
            batch: Feature matrix and labels from the fixed validation partition.
            batch_idx: Lightning's zero-based batch number. Unused here.
        """
        features, labels = batch
        self.validation_metrics.update(self(features), labels)

    def test_step(self, batch: TensorBatch, batch_idx: int) -> None:
        """Add one test batch to final-assessment metrics.

        Args:
            batch: Feature matrix and labels from the fixed test partition.
            batch_idx: Lightning's zero-based batch number. Unused here.
        """
        features, labels = batch
        self.test_metrics.update(self(features), labels)

    def on_validation_epoch_end(self) -> None:
        """Log complete validation metrics and clear them for the next epoch."""
        self.log_dict(
            {
                f"val/{name}": value
                for name, value in self.validation_metrics.compute().items()
            }
        )
        self.validation_metrics.reset()

    def on_test_epoch_end(self) -> None:
        """Log complete test metrics and clear their states."""
        self.log_dict(
            {
                f"test/{name}": value
                for name, value in self.test_metrics.compute().items()
            }
        )
        self.test_metrics.reset()

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Use AdamW and one cosine learning-rate update after each epoch."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.recipe.learning_rate,
            weight_decay=self.recipe.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.recipe.epochs
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def on_load_checkpoint(self, checkpoint: dict[str, object]) -> None:
        """Reject checkpoints whose inputs or modeling choices differ from this run.

        Args:
            checkpoint: Full Lightning checkpoint dictionary containing the saved
                `ExperimentIdentity`, model/loss settings, and optimization recipe.

        Raises:
            ValueError: Dataset contents, partition settings, supplied provenance,
                feature schema, model, or objective differ. During training resumption,
                the recipe and training batch size must also match. Evaluation permits
                another device, batch size, worker count, or location for identical
                files.
        """
        # Validate the checkpoint description before accepting its tensors or optimizer
        # state.
        saved = CheckpointSettings.model_validate(checkpoint["hyper_parameters"])
        identity = saved.identity
        if (
            saved.model_settings != self.model_settings
            or saved.objective != self.objective_settings
        ):
            raise ValueError("Checkpoint model or objective differs.")
        # Relocated files and evaluation loader choices may differ when content and
        # groups match.
        execution_fields = {
            "data": {
                "path",
                "structural_path",
                "examples_path",
                "workers",
                "batch_size",
            }
        }
        if identity.model_dump(exclude=execution_fields) != self.identity.model_dump(
            exclude=execution_fields
        ):
            raise ValueError("Checkpoint dataset, split, or provenance differs.")

        # Evaluation can use another device or batch size without changing its rows.
        if self.trainer.state.fn == TrainerFn.FITTING:
            recipe = saved.recipe
            if (
                recipe.model_dump(exclude={"accelerator"})
                != self.recipe.model_dump(exclude={"accelerator"})
                or identity.data.batch_size != self.identity.data.batch_size
            ):
                raise ValueError("Checkpoint training recipe or batch size differs.")
