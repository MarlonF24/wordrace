"""Generate labeled data and train or evaluate the directed-distance baseline.

Run as a module with --help. Pydantic validates CLI/environment settings;
Lightning manages training, device placement, logging, and resumable checkpoints.
Training dependencies are intentionally absent from the inference import path.
"""

import json
import math
from collections.abc import Mapping
from hashlib import file_digest
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import torch
from lightning import LightningDataModule, LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset
from torchmetrics import MeanMetric, MetricCollection, SumMetric
from torchmetrics.classification import BinaryPrecision, BinaryRecall, BinarySpecificity
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score

from search_agent.search.deep_learn.cost_apprx import MapCostDataset, SamplingStrategy
from search_agent.search.deep_learn.cost_model import (
    COST_FEATURE_COUNT,
    GRAPH_SETTING_COLUMNS,
    TARGET_EMBEDDING_COLUMNS,
    CostApproximation,
    CostApproximationLoss,
    CostPrediction,
)

VALIDATION_COST_MAE = "val/reachable_cost_mae"
type TensorBatch = tuple[Tensor, Tensor]


class DataSettings(BaseModel, extra="forbid", frozen=True, allow_inf_nan=False):
    """Select a tensor dataset and reproducible evaluation partitions.

    Target splitting groups identical target embeddings, including embedding
    collisions. Sources can still occur across partitions. Configuration
    splitting groups the lemma/field/POS masks. Row splitting measures new pairs
    among potentially familiar endpoints and settings. Revision strings are
    user-supplied provenance; use 'unrecorded' when provenance is unavailable.
    """

    path: Path = Path("search_agent/search/deep_learn/data/cost_approx_dataset.pt")
    graph_revision: Annotated[str, Field(min_length=1)] = "unrecorded"
    embeddings_revision: Annotated[str, Field(min_length=1)] = "unrecorded"
    split_by: Literal["target", "configuration", "row"] = "target"
    validation_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.1
    test_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.1
    batch_size: PositiveInt = 512
    workers: NonNegativeInt = 0

    @model_validator(mode="after")
    def require_training_fraction(self) -> Self:
        """Reserve at least one fraction of the data for training."""
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("Validation and test fractions must sum to less than one.")
        return self


class ExperimentIdentity(BaseModel, extra="forbid", frozen=True):
    """Identify the exact tensor artifact and partition/loader configuration.

    The hash checks content independently of the supplied provenance strings.
    The training recipe is recorded separately in the checkpoint.
    """

    dataset_sha256: str
    split_seed: int
    data: DataSettings
    feature_count: int = COST_FEATURE_COUNT


class GenerationSettings(BaseModel, extra="forbid", frozen=True, allow_inf_nan=False):
    """Configure exact labels using the existing database and graph generator.

    A reachable share of None preserves the naturally sampled class balance.
    Fixed shares change the class prior and must be considered when interpreting
    reachability probabilities. Generation requires database embeddings and the
    graph snapshot matching data.graph_revision.
    """

    examples: PositiveInt = 500_000
    source_batch_size: PositiveInt = 4
    target_batch_size: PositiveInt = 4096
    batches_in_embedding_cache: PositiveInt = 16
    lexical_field_prob_yes: Annotated[float, Field(ge=0, le=1)] = 0.8
    pos_prob_yes: Annotated[float, Field(ge=0, le=1)] = 0.8
    reachable_share: Annotated[float, Field(ge=0, le=1)] | None = None
    source_sampling: SamplingStrategy = "random"


class TrainingSettings(BaseModel, extra="forbid", frozen=True, allow_inf_nan=False):
    """Configure AdamW, epoch-based cosine decay, and Lightning services.

    Patience counts validation checks without improvement. None disables early
    stopping. Precision and accelerator values are passed to Lightning. Training
    uses one device; interrupted runs resume with the same complete recipe.
    """

    epochs: PositiveInt = 30
    learning_rate: PositiveFloat = 1e-4
    weight_decay: NonNegativeFloat = 0.01
    reachability_weight: NonNegativeFloat = 0.5
    balance_reachability: bool = True
    gradient_clip_val: NonNegativeFloat = 1.0
    patience: PositiveInt | None = None
    accelerator: Literal["auto", "cpu", "gpu"] = "auto"
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "32-true"
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    deterministic: bool = True


class ExperimentSettings(BaseSettings):
    """Configure generation, training, or checkpoint evaluation.

    CLI arguments override WORDRACE_TRAIN_ environment variables and defaults.
    Nested settings use dotted CLI names or double underscores in environment
    variables. Paths are relative to the process working directory.
    """

    model_config = SettingsConfigDict(
        env_prefix="WORDRACE_TRAIN_",
        env_nested_delimiter="__",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        extra="forbid",
        frozen=True,
    )
    mode: Literal["generate", "train", "evaluate"] = "train"
    data: DataSettings = Field(default_factory=DataSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    output_dir: Path = Path("search_agent/search/deep_learn/runs/baseline")
    checkpoint: Path | None = None

    @model_validator(mode="after")
    def require_evaluation_checkpoint(self) -> Self:
        """Reject evaluation without a saved Lightning checkpoint."""
        if self.mode == "evaluate" and self.checkpoint is None:
            raise ValueError("Evaluation requires --checkpoint.")
        return self


def split_indices(
    features: Tensor, settings: DataSettings, seed: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Return train/validation/test indices with deterministic disjoint groups.

    Fractions apply to groups, so row fractions can differ. At least one group
    is reserved for each partition. Fewer than three distinct groups raises
    ValueError. Grouping uses stored features and needs no dictionary access.
    """
    # Group rows before shuffling so an evaluation target/configuration cannot leak.
    columns = {
        "target": TARGET_EMBEDDING_COLUMNS,
        "configuration": GRAPH_SETTING_COLUMNS,
    }
    if settings.split_by == "row":
        groups = np.arange(len(features))
    else:
        _, groups = np.unique(
            features[:, columns[settings.split_by]].cpu().numpy(),
            axis=0,
            return_inverse=True,
        )
    group_count = int(groups.max()) + 1 if len(groups) else 0
    if group_count < 3:
        raise ValueError("Splitting requires at least three distinct groups.")

    # Assign whole groups and leave a nonempty training partition.
    order = np.random.default_rng(seed).permutation(group_count)
    validation_count = max(1, int(group_count * settings.validation_fraction))
    test_count = max(1, int(group_count * settings.test_fraction))
    if validation_count + test_count >= group_count:
        raise ValueError("Split fractions leave no training groups.")
    partition = np.zeros(group_count, dtype=np.int8)
    partition[order[:validation_count]] = 1
    partition[order[validation_count : validation_count + test_count]] = 2
    training, validation, test = (
        torch.from_numpy(np.flatnonzero(partition[groups] == index))
        for index in range(3)
    )
    return training, validation, test


class CostDataModule(LightningDataModule):
    """Load persisted tensors and expose fixed evaluation partitions to Lightning."""

    def __init__(self, settings: DataSettings, seed: int) -> None:
        """Store loader settings and the seed used for group assignment/shuffling."""
        super().__init__()
        self.settings, self.seed = settings, seed
        self.shuffle_generator = torch.Generator().manual_seed(seed)
        self.partitions: (
            tuple[Subset[TensorBatch], Subset[TensorBatch], Subset[TensorBatch]] | None
        ) = None
        self.indices: tuple[Tensor, Tensor, Tensor] | None = None

    def setup(self, stage: str | None = None) -> None:
        """Load once and reject nonfinite rows or unsupported negative labels."""
        if self.partitions is not None:
            return
        dataset = MapCostDataset.load(self.settings.path)
        if (
            not torch.isfinite(dataset.features).all()
            or not torch.isfinite(dataset.labels).all()
        ):
            raise ValueError("Dataset features and labels must be finite.")
        if not (
            (dataset.labels >= 0) | (dataset.labels == dataset.SENTINEL_LABEL)
        ).all():
            raise ValueError(
                "Labels must be nonnegative distances or the unreachable sentinel."
            )
        self.indices = split_indices(dataset.features, self.settings, self.seed)
        training, validation, test = (
            Subset(dataset, indices.tolist()) for indices in self.indices
        )
        self.partitions = training, validation, test
        if not (dataset.labels[self.indices[1]] >= 0).any():
            raise ValueError("Validation requires reachable rows for model selection.")

    def _loader(self, partition: int, shuffle: bool = False) -> DataLoader[TensorBatch]:
        """Build a standard loader; pinning is useful when CUDA is available."""
        if self.partitions is None:
            raise RuntimeError("Call setup before requesting a data loader.")
        return DataLoader(
            self.partitions[partition],
            batch_size=self.settings.batch_size,
            shuffle=shuffle,
            num_workers=self.settings.workers,
            generator=self.shuffle_generator
            if shuffle
            else torch.Generator().manual_seed(self.seed),
            persistent_workers=self.settings.workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def state_dict(self) -> dict[str, Tensor]:
        """Persist shuffle state so an epoch-boundary resume continues its sequence."""
        return {"shuffle_rng": self.shuffle_generator.get_state()}

    def load_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        """Restore the generator shared by the training loader."""
        self.shuffle_generator.set_state(state_dict["shuffle_rng"])

    def train_dataloader(self) -> DataLoader[TensorBatch]:
        """Return shuffled training rows."""
        return self._loader(0, shuffle=True)

    def val_dataloader(self) -> DataLoader[TensorBatch]:
        """Return the complete fixed validation partition."""
        return self._loader(1)

    def test_dataloader(self) -> DataLoader[TensorBatch]:
        """Return the complete fixed test partition."""
        return self._loader(2)


class CostMetrics(nn.Module):
    """Accumulate sufficient statistics across batches before computing metrics.

    Regression includes reachable rows only. Undefined regression metrics return
    NaN for no reachable rows (or fewer than two for R²). Classification uses
    zero for undefined precision/recall. Residual standard deviation is the
    population statistic over all reachable rows.
    """

    def __init__(self) -> None:
        """Create independent TorchMetrics states for one evaluation partition."""
        super().__init__()
        self.regression = MetricCollection(
            {
                "reachable_cost_mae": MeanAbsoluteError(),
                "reachable_cost_mse": MeanSquaredError(),
            }
        )
        self.r2 = R2Score()
        self.bias = MeanMetric()
        self.reachable_count = SumMetric()
        self.classification = MetricCollection(
            {
                "reachability_precision": BinaryPrecision(),
                "reachability_recall": BinaryRecall(),
                "reachability_specificity": BinarySpecificity(),
            }
        )

    def update(self, prediction: CostPrediction, labels: Tensor) -> None:
        """Add predictions without retaining computation graphs or full batches."""
        reachable = labels >= 0
        self.classification.update(prediction.reachable_logit >= 0, reachable)
        self.reachable_count.update(reachable.sum())
        if reachable.any():
            costs, targets = (
                prediction.cost[reachable].float(),
                labels[reachable].float(),
            )
            self.regression.update(costs, targets)
            self.r2.update(costs, targets)
            self.bias.update(costs - targets)

    def compute(self) -> dict[str, Tensor]:
        """Compute whole-partition results, handling undefined regression explicitly."""
        count = self.reachable_count.compute()
        undefined = torch.full_like(count, float("nan"))
        result = self.classification.compute()
        if count > 0:
            result.update(self.regression.compute())
            result["reachable_cost_residual_std"] = (
                (result.pop("reachable_cost_mse") - self.bias.compute().square())
                .clamp_min(0)
                .sqrt()
            )
        else:
            result.update(
                reachable_cost_mae=undefined, reachable_cost_residual_std=undefined
            )
        result["reachable_cost_r2"] = self.r2.compute() if count >= 2 else undefined
        result["reachable_rows"] = count
        return result

    def reset(self) -> None:
        """Clear states before the next validation or test pass."""
        for metric in (
            self.regression,
            self.r2,
            self.bias,
            self.reachable_count,
            self.classification,
        ):
            metric.reset()


class CostTask(LightningModule):
    """Train the existing model while Lightning manages the execution lifecycle."""

    def __init__(self, recipe: TrainingSettings, identity: ExperimentIdentity) -> None:
        """Store the training recipe and artifact identity in every checkpoint."""
        super().__init__()
        self.save_hyperparameters(
            {
                "recipe": recipe.model_dump(mode="json"),
                "identity": identity.model_dump(mode="json"),
            }
        )
        self.recipe, self.identity = recipe, identity
        self.model = CostApproximation()
        self.loss = CostApproximationLoss(
            recipe.reachability_weight, recipe.balance_reachability
        )
        self.validation_metrics, self.test_metrics = CostMetrics(), CostMetrics()

    def forward(self, features: Tensor) -> CostPrediction:
        """Return distance predictions and reachability logits."""
        return self.model(features)

    def training_step(self, batch: TensorBatch, batch_idx: int) -> Tensor:
        """Return the joint loss; Lightning performs backpropagation and updates."""
        features, labels = batch
        loss = self.loss(self(features), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("The training loss is not finite.")
        self.log(
            "train/loss", loss, batch_size=len(labels), on_epoch=True, on_step=False
        )
        return loss

    def validation_step(self, batch: TensorBatch, batch_idx: int) -> None:
        """Accumulate validation statistics over reachable and unreachable rows."""
        features, labels = batch
        self.validation_metrics.update(self(features), labels)

    def test_step(self, batch: TensorBatch, batch_idx: int) -> None:
        """Accumulate test statistics without selecting checkpoints from test data."""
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
        """Validate evaluation identity and, when resuming, the optimization recipe."""
        saved = checkpoint["hyper_parameters"]
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint hyperparameters are missing.")
        identity = ExperimentIdentity.model_validate(saved.get("identity"))
        execution_fields = {"data": {"path", "workers", "batch_size"}}
        if identity.model_dump(exclude=execution_fields) != self.identity.model_dump(
            exclude=execution_fields
        ):
            raise ValueError("Checkpoint dataset, split, or provenance differs.")

        # Evaluation can use another device or batch size without changing its rows.
        if self.trainer.state.fn == TrainerFn.FITTING:
            recipe = TrainingSettings.model_validate(saved.get("recipe"))
            if (
                recipe.model_dump(exclude={"accelerator"})
                != self.recipe.model_dump(exclude={"accelerator"})
                or identity.data.batch_size != self.identity.data.batch_size
            ):
                raise ValueError("Checkpoint training recipe or batch size differs.")


def sha256_file(path: Path) -> str:
    """Hash artifact contents without reading the whole file into memory."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(settings: ExperimentSettings) -> list[Mapping[str, float]]:
    """Generate data or train/evaluate a reproducible baseline experiment.

    Training writes configuration, split indices, full Lightning checkpoints,
    test metrics, and CPU inference weights from the best validation checkpoint.
    Existing run directories require an explicit checkpoint to avoid overwriting
    an experiment. Generation refuses to overwrite a dataset. Neither operation
    promotes weights into the deployed model artifact.
    """
    seed_everything(settings.training.seed, workers=True)
    if settings.mode == "generate":
        if settings.data.path.exists():
            raise FileExistsError(settings.data.path)
        MapCostDataset.generate(
            n_examples=settings.generation.examples,
            path=settings.data.path,
            rng_seed=settings.training.seed,
            **settings.generation.model_dump(exclude={"examples"}),
        )
        settings.data.path.with_suffix(".json").write_text(
            settings.model_dump_json(indent=2)
        )
        return []

    if (
        settings.mode == "train"
        and settings.output_dir.exists()
        and settings.checkpoint is None
    ):
        raise FileExistsError(
            f"Use a new output directory or --checkpoint: {settings.output_dir}"
        )

    # Content hashes and settings identify the exact data and evaluation partition.
    data = CostDataModule(settings.data, settings.training.seed)
    data.setup()
    identity = ExperimentIdentity(
        dataset_sha256=sha256_file(settings.data.path),
        split_seed=settings.training.seed,
        data=settings.data,
    )
    task = CostTask(settings.training, identity)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    if settings.checkpoint is None:
        settings.output_dir.joinpath("config.json").write_text(
            settings.model_dump_json(indent=2)
        )
        torch.save(data.indices, settings.output_dir / "split_indices.pt")

    # Lightning retains optimizer, scheduler, epoch, and callback state for resuming.
    checkpoint = ModelCheckpoint(
        dirpath=settings.output_dir / "checkpoints",
        filename="best",
        monitor=VALIDATION_COST_MAE,
        mode="min",
        save_last=True,
    )
    callbacks: list[Callback] = [checkpoint]
    if settings.training.patience is not None:
        callbacks.append(
            EarlyStopping(
                monitor=VALIDATION_COST_MAE,
                mode="min",
                patience=settings.training.patience,
            )
        )
    trainer = Trainer(
        accelerator=settings.training.accelerator,
        devices=1,
        precision=settings.training.precision,
        max_epochs=settings.training.epochs,
        deterministic=settings.training.deterministic,
        gradient_clip_val=settings.training.gradient_clip_val,
        callbacks=callbacks,
        logger=CSVLogger(settings.output_dir, name="metrics"),
        log_every_n_steps=50,
    )
    if settings.mode == "evaluate":
        return trainer.test(task, datamodule=data, ckpt_path=settings.checkpoint)
    trainer.fit(task, datamodule=data, ckpt_path=settings.checkpoint)
    results = trainer.test(task, datamodule=data, ckpt_path="best")

    # Export only the baseline model tensors so inference never needs Lightning.
    torch.save(
        {name: value.detach().cpu() for name, value in task.model.state_dict().items()},
        settings.output_dir / "candidate_CostApproximation.pt",
    )
    settings.output_dir.joinpath("identity.json").write_text(
        identity.model_dump_json(indent=2)
    )
    report = [
        {
            name: value if math.isfinite(value) else None
            for name, value in metrics.items()
        }
        for metrics in results
    ]
    settings.output_dir.joinpath("test_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    return results


if __name__ == "__main__":
    # Pydantic validates command-line values before any dataset or model is opened.
    run(CliApp.run(ExperimentSettings))
