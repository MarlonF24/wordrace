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

from search_agent.search.deep_learn.data.route_examples import SourceCohort
from search_agent.search.deep_learn.data.sampling import SamplingStrategy
from search_agent.search.deep_learn.features.schema import COST_FEATURE_COUNT
from search_agent.search.deep_learn.models.config import DenseMLPSettings, ModelSettings
from search_agent.search.deep_learn.training.objectives import ObjectiveSettings


class DataSettings(BaseModel, extra="forbid", frozen=True, allow_inf_nan=False):
    """Choose the saved examples, their evaluation groups, and how batches are loaded.

    A partition is one set of rows used for training, validation or final testing.
    Endpoint groups use the word IDs in examples_path when available. Otherwise,
    rows with identical endpoint vectors stay together, including vectors shared
    by different words. Holding out targets reserves complete target groups for
    evaluation. A source word can still occur in both training and evaluation.
    Reserving 10% of groups can produce more or fewer than 10% of the rows because
    groups can contain different numbers of examples.

    Attributes:
        path: Tensor dataset created by `MapCostDataset.save`. It contains the base
            language features and cost labels, without appended graph features.
        graph_revision: Name of the graph release used to produce the labels.
            "unrecorded" means that this origin is unknown. It is not inferred.
        embeddings_revision: Identifier for the encoder and settings that produced
            the word vectors. Use "unrecorded" if that information is unavailable.
        split_seed: Random seed for assigning groups to partitions and shuffling
            training rows. Keep this fixed when comparing different model seeds.
        structural_path: Optional file with additional graph features in the same
            row order as `path`. Its dataset hash must match. None adds no columns.
        examples_path: Optional data.route_examples.ExampleMetadata file with explicit
            endpoint IDs and legal-move comparisons. With this file, endpoint
            partitions use word IDs instead of inferring identities from vectors.
        split_by: "target" keeps all examples for one target word together.
            "source" does the same for source words. The group uses word IDs when
            examples_path is supplied and exact vectors otherwise. "configuration"
            keeps each combination of game rules together, such as definitions-only
            with base-form links and all POS tags enabled. "row" assigns individual
            examples, allowing both words and rule combinations in multiple sets.
        validation_fraction: Fraction of distinct groups reserved for choosing the
            best model. Must be between zero and one, excluding the endpoints.
        test_fraction: Fraction of distinct groups reserved for final evaluation.
            Together with `validation_fraction`, this must leave training groups.
        batch_size: Maximum number of examples loaded for one model call.
        training_cohorts: Optional source-sampling groups retained for fitting.
            Validation/test rows remain unchanged. See data.route_examples.SourceCohort.
        max_training_rows: Optional deterministic row cap applied after training-group
            filtering, allowing matched-volume data comparisons.
        workers: Number of additional DataLoader processes. Zero loads batches in
            the training process. Positive values keep those worker processes alive.

    Example:
        With `split_by="target"`, all examples whose target vector represents
        "apple" enter one partition, even if they have different source words.
    """

    path: Path = Path(
        "search_agent/search/deep_learn/artifacts/datasets/cost_approx_dataset.pt"
    )
    graph_revision: Annotated[str, Field(min_length=1)] = "unrecorded"
    embeddings_revision: Annotated[str, Field(min_length=1)] = "unrecorded"
    split_seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    structural_path: Path | None = None
    examples_path: Path | None = None
    split_by: Literal["target", "source", "configuration", "row"] = "target"
    validation_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.1
    test_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.1
    batch_size: PositiveInt = 512
    workers: NonNegativeInt = 0
    training_cohorts: tuple[SourceCohort, ...] | None = None
    max_training_rows: PositiveInt | None = None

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

    Attributes:
        dataset_sha256: Content hash of `DataSettings.path`.
        data: Settings used to load and partition the base dataset. Paths, worker
            count, and evaluation batch size may change without changing its rows.
        structural_sha256: Content hash of the additional graph-feature file, or
            None when no additional graph features are used.
        structural_schema: Ordered names of the appended graph-feature columns.
            An empty tuple means there are no appended columns.
        feature_count: Number of columns supplied to the model before its optional
            feature removal. Includes the base columns and appended graph columns.
        examples_sha256: Content hash of the explicit endpoint/comparison metadata,
            or None for historical datasets that contain only language vectors.
    """

    dataset_sha256: str
    data: DataSettings
    structural_sha256: str | None = None
    structural_schema: tuple[str, ...] = ()
    feature_count: int = COST_FEATURE_COUNT
    examples_sha256: str | None = None


class GenerationSettings(BaseModel, extra="forbid", frozen=True, allow_inf_nan=False):
    """Choose how exact search produces a finite dataset of word pairs.

    Generation reads embeddings from PostgreSQL and routes from the exported graph.
    Those sources must describe the same vocabulary and releases. Each generated
    matrix reuses a few source words against many targets, so more rows do not
    necessarily mean more distinct source words.

    Attributes:
        examples: Total number of word pairs to retain, including unreachable pairs.
        source_batch_size: Number of source words in one cost matrix.
        target_batch_size: Number of target words compared with every source in that
            matrix. Four sources and 4096 targets produce 16,384 labeled pairs.
        batches_in_embedding_cache: Multiplier used to size the in-memory pool of
            database embeddings. See `IterCostDataset.embedding_rows_per_batch`.
            A larger pool permits more distinct sampled words and uses more RAM.
        lexical_field_prob_yes: Probability of enabling each dictionary field when
            sampling rules for a matrix. At least one field is always enabled.
        pos_prob_yes: Probability of enabling each Wink part-of-speech tag when
            sampling rules. At least one tag is always enabled.
        reachable_share: Desired fraction of reachable pairs, or None to retain the
            naturally sampled balance. The reachable count is rounded down to an
            integer. Imposing a fraction changes the observed class probabilities.
        source_sampling: "random" samples source words from the embedding pool.
            "neighbors" prefers cached words reached by a legal outgoing link and
            falls back to random pool entries when no eligible neighbor is found.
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
    """Control weight updates and the hardware used by one training run.

    AdamW updates the weights, and cosine decay reduces the learning rate once per
    epoch. One epoch visits the complete training partition. Changing the epoch
    horizon also changes this schedule, so it requires a new run rather than a
    resume with different settings.

    Attributes:
        epochs: Maximum number of complete passes through the training rows.
        learning_rate: Initial size of AdamW's weight updates, before cosine decay.
        weight_decay: AdamW penalty that discourages large weights. Zero disables it.
        gradient_clip_val: Maximum gradient norm before an optimizer update. Zero
            leaves gradients unclipped. Clipping limits unusually large updates.
        patience: Number of validation checks without improved MAE before stopping
            early. None permits all configured epochs.
        accelerator: "cpu" or "gpu" selects the device family. "auto" lets Lightning
            choose. The run uses one device.
        precision: "32-true" uses float32. "16-mixed" and "bf16-mixed" use lower
            precision for suitable operations while retaining higher-precision state.
        seed: Seed for model initialization and training randomness. Partition
            assignment is controlled separately by `DataSettings.split_seed`.
        deterministic: Ask Lightning/PyTorch to use deterministic operations.
            Unsupported operations can fail instead of silently varying results.
    """

    epochs: PositiveInt = 30
    learning_rate: PositiveFloat = 1e-4
    weight_decay: NonNegativeFloat = 0.01
    gradient_clip_val: NonNegativeFloat = 1.0
    patience: PositiveInt | None = None
    accelerator: Literal["auto", "cpu", "gpu"] = "auto"
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "32-true"
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    deterministic: bool = True


class ExperimentSettings(BaseSettings):
    """Describe one generation, training, or checkpoint-evaluation operation.

    CLI values override environment variables with the `WORDRACE_TRAIN_` prefix.
    Use dotted CLI names (`--training.epochs`) or two underscores in environment
    names (`WORDRACE_TRAIN_TRAINING__EPOCHS`). Paths refer to the current working
    directory, not the directory containing this module.

    Attributes:
        mode: "generate" writes examples. "train" fits or resumes a model.
            "validate" evaluates a checkpoint on validation rows. "evaluate" uses
            test rows. The last two modes require `checkpoint`.
        data: Dataset location, partitioning rules, and batch-loading settings.
        generation: Sampling recipe used only in "generate" mode.
        training: Optimizer recipe, random seed, device, and precision settings.
        model: Architecture and input-selection settings. See `models.config.ModelSettings`.
        objective: Rules for combining cost and reachability errors. See
            `objectives.ObjectiveSettings`.
        test_after_fit: Evaluate the best checkpoint on test rows after training.
            False returns validation results only. Screening plans require False.
        output_dir: Directory receiving configuration, partition indices, metrics,
            checkpoints, and the prediction bundle. New training requires a fresh
            directory unless a checkpoint is explicitly supplied.
        checkpoint: Complete Lightning checkpoint to resume or evaluate. None starts
            new weights. A prediction-only `candidate_model.pt` cannot resume training.
    """

    model_config = SettingsConfigDict(
        env_prefix="WORDRACE_TRAIN_",
        env_nested_delimiter="__",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        extra="forbid",
        frozen=True,
    )
    mode: Literal["generate", "train", "validate", "evaluate"] = "train"
    data: DataSettings = Field(default_factory=DataSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    model: ModelSettings = Field(default_factory=DenseMLPSettings)
    objective: ObjectiveSettings = Field(default_factory=ObjectiveSettings)
    test_after_fit: bool = False
    output_dir: Path = Path("search_agent/search/deep_learn/runs/baseline")
    checkpoint: Path | None = None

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
