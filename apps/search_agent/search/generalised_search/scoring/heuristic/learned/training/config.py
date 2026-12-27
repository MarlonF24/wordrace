"""Validate data, model and optimizer settings before generation or training.

Configuration contains no execution logic. Data paths and partition settings form
the identity checked when resuming a saved checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples import (
    SourceCohort,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    DenseMLPSettings,
    ModelSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.objectives import (
    ObjectiveSettings,
)


class DataSettings(BaseModel, extra="forbid", frozen=True, allow_inf_nan=False):
    """Choose the saved examples, their evaluation groups, and how batches are loaded.

    A partition is one set of rows used for training, validation or final testing.
    Endpoint groups use the word IDs in examples_path when available. Otherwise,
    rows with identical endpoint vectors stay together, including vectors shared
    by different words. Holding out targets reserves complete target groups for
    evaluation. A source word can still occur in both training and evaluation.
    Reserving 10% of groups can produce more or fewer than 10% of the rows because
    groups can contain different numbers of examples.

    Example:
        With `split_by="target"`, all examples whose target vector represents
        "apple" enter one partition, even if they have different source words.
    """

    path: Path = Path(
        "search_agent/search/generalised_search/scoring/heuristic/learned/artifacts/datasets/cost_approx_dataset.pt"
    )
    """Tensor dataset created by `MapCostDataset.save`. It contains the base
    language features and cost labels, without appended graph features."""
    graph_revision: Annotated[str, Field(min_length=1)] = "unrecorded"
    """Name of the graph release used to produce the labels.
    "unrecorded" means that this origin is unknown. It is not inferred."""
    embeddings_revision: Annotated[str, Field(min_length=1)] = "unrecorded"
    """Identifier for the encoder and settings that produced
    the word vectors. Use "unrecorded" if that information is unavailable."""
    split_seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    """Random seed for assigning groups to partitions and shuffling
    training rows. Keep this fixed when comparing different model seeds."""
    structural_path: Path | None = None
    """Optional file with additional graph features in the same
    row order as `path`. Its dataset hash must match. None adds no columns."""
    examples_path: Path | None = None
    """Optional data.route_examples.ExampleMetadata file with explicit
    endpoint IDs and legal-move comparisons. With this file, endpoint
    partitions use word IDs instead of inferring identities from vectors."""
    split_by: Literal["target", "source", "configuration", "row"] = "target"
    """"target" keeps all examples for one target word together.
    "source" does the same for source words. The group uses word IDs when
    examples_path is supplied and exact vectors otherwise. "configuration"
    keeps each combination of game rules together, such as definitions-only
    with base-form links and all POS tags enabled. "row" assigns individual
    examples, allowing both words and rule combinations in multiple sets."""
    validation_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.1
    """Fraction of distinct groups reserved for choosing the
    best model. Must be between zero and one, excluding the endpoints."""
    test_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.1
    """Fraction of distinct groups reserved for final evaluation.
    Together with `validation_fraction`, this must leave training groups."""
    batch_size: PositiveInt = 512
    """Maximum number of examples loaded for one model call."""
    workers: NonNegativeInt = 0
    """Number of additional DataLoader processes. Zero loads batches in
    the training process. Positive values keep those worker processes alive."""
    training_cohorts: tuple[SourceCohort, ...] | None = None
    """Optional source-sampling groups retained for fitting.
    Validation/test rows remain unchanged. See data.route_examples.SourceCohort."""
    max_training_rows: PositiveInt | None = None
    """Optional deterministic row cap applied after training-group
    filtering, allowing matched-volume data comparisons."""

    @model_validator(mode="after")
    def require_training_fraction(self) -> Self:
        """Reserve at least one fraction of the data for training."""
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("Validation and test fractions must sum to less than one.")
        return self


class ExperimentIdentity(BaseModel, extra="forbid", frozen=True):
    """Record which inputs and partitions a checkpoint belongs to.

    A SHA-256 hash identifies file contents, even if the file is moved. It does not
    recover a missing graph release or encoder revision. Resume/evaluation checks
    compare these records before accepting the checkpoint's model weights.
    """

    dataset_sha256: str
    """Content hash of `DataSettings.path`."""
    data: DataSettings
    """Settings used to load and partition the base dataset. Paths, worker
    count, and evaluation batch size may change without changing its rows."""
    structural_sha256: str | None = None
    """Content hash of the additional graph-feature file, or
    None when no additional graph features are used."""
    structural_schema: tuple[str, ...] = ()
    """Ordered names of the appended graph-feature columns.
    An empty tuple means there are no appended columns."""
    feature_count: int = COST_FEATURE_COUNT
    """Number of columns supplied to the model before its optional
    feature removal. Includes the base columns and appended graph columns."""
    examples_sha256: str | None = None
    """Content hash of the explicit endpoint/comparison metadata,
    or None for historical datasets that contain only language vectors."""


class TrainingSettings(BaseModel, extra="forbid", frozen=True, allow_inf_nan=False):
    """Control weight updates and the hardware used by one training run.

    AdamW updates the weights, and cosine decay reduces the learning rate once per
    epoch. One epoch visits the complete training partition. Changing the epoch
    horizon also changes this schedule, so it requires a new run rather than a
    resume with different settings.
    """

    epochs: PositiveInt = 30
    """Maximum number of complete passes through the training rows."""
    learning_rate: PositiveFloat = 1e-4
    """Initial size of AdamW's weight updates, before cosine decay."""
    weight_decay: NonNegativeFloat = 0.01
    """AdamW penalty that discourages large weights. Zero disables it."""
    gradient_clip_val: NonNegativeFloat = 1.0
    """Maximum gradient norm before an optimizer update. Zero
    leaves gradients unclipped. Clipping limits unusually large updates."""
    patience: PositiveInt | None = None
    """Number of validation checks without improved MAE before stopping
    early. None permits all configured epochs."""
    accelerator: Literal["auto", "cpu", "gpu"] = "auto"
    """"cpu" or "gpu" selects the device family. "auto" lets Lightning
    choose. The run uses one device."""
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "32-true"
    """"32-true" uses float32. "16-mixed" and "bf16-mixed" use lower
    precision for suitable operations while retaining higher-precision state."""
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    """Seed for model initialization and training randomness. Partition
    assignment is controlled separately by `DataSettings.split_seed`."""
    deterministic: bool = True
    """Ask Lightning/PyTorch to use deterministic operations.
    Unsupported operations can fail instead of silently varying results."""


class ExperimentSettings(BaseSettings):
    """Describe one generation, training, or checkpoint-evaluation operation.

    CLI values override environment variables with the `WORDRACE_TRAIN_` prefix.
    Use dotted CLI names (`--training.epochs`) or two underscores in environment
    names (`WORDRACE_TRAIN_TRAINING__EPOCHS`). Paths refer to the current working
    directory, not the directory containing this module.
    """

    model_config = SettingsConfigDict(
        env_prefix="WORDRACE_TRAIN_",
        env_nested_delimiter="__",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        extra="forbid",
        frozen=True,
    )
    mode: Literal["train", "validate", "evaluate"] = "train"
    """"train" fits or resumes a model.
    "validate" evaluates a checkpoint on validation rows. "evaluate" uses
    test rows. The last two modes require `checkpoint`."""
    data: DataSettings = Field(default_factory=DataSettings)
    """Dataset location, partitioning rules, and batch-loading settings."""
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    """Optimizer recipe, random seed, device, and precision settings."""
    model: ModelSettings = Field(default_factory=DenseMLPSettings)
    """Architecture and input-selection settings. See `models.config.ModelSettings`."""
    objective: ObjectiveSettings = Field(default_factory=ObjectiveSettings)
    """Rules for combining cost and reachability errors. See
    `objectives.ObjectiveSettings`."""
    test_after_fit: bool = False
    """Evaluate the best checkpoint on test rows after training.
    False returns validation results only. Screening plans require False."""
    output_dir: Path = Path(
        "search_agent/search/generalised_search/scoring/heuristic/learned/runs/baseline"
    )
    """Directory receiving configuration, partition indices, metrics,
    checkpoints, and the prediction bundle. New training requires a fresh
    directory unless a checkpoint is explicitly supplied."""
    checkpoint: Path | None = None
    """Complete Lightning checkpoint to resume or evaluate. None starts
    new weights. A prediction-only `candidate_model.pt` cannot resume training."""

    @model_validator(mode="after")
    def require_consistent_operation(self) -> Self:
        """Require evaluation checkpoints and matching model/loss output choices."""
        # Evaluation needs complete training state rather than a prediction-only bundle.
        if self.mode in {"validate", "evaluate"} and self.checkpoint is None:
            raise ValueError("Validation/evaluation requires --checkpoint.")

        # Cost-group supervision requires the model to produce the corresponding group scores.
        if bool(self.model.cost_categories) != bool(
            self.objective.cost_classification_weight
        ):
            raise ValueError(
                "Cost categories and their classification objective must be enabled together."
            )
        return self
