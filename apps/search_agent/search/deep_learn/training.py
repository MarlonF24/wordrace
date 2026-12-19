"""Generate word-pair examples, train distance models, and evaluate saved models.

Each example contains two word embeddings (numeric descriptions of word meaning)
and the game rules that determine which dictionary links can be followed. Its
label is the exact number of moves from the source word to the target, or -1
when no route exists. See `cost_model.COST_FEATURE_SLICES` for the input columns.

`DataSettings` determines which examples belong to training, validation, and
test. Training updates the model weights. Validation chooses the saved model.
Test is a separate final assessment. `run` coordinates these operations through
Lightning. A full Lightning checkpoint can resume training, whereas the smaller
bundle written by `models.export_model` is for prediction only.
"""

from __future__ import annotations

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
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchmetrics import MeanMetric, MetricCollection, SumMetric
from torchmetrics.classification import BinaryPrecision, BinaryRecall, BinarySpecificity
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score

from search_agent.search.deep_learn.cost_apprx import MapCostDataset, SamplingStrategy
from search_agent.search.deep_learn.cost_model import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    GRAPH_SETTING_COLUMNS,
    TARGET_EMBEDDING_COLUMNS,
    CostPrediction,
)
from search_agent.search.deep_learn.models import (
    ExperimentModel,
    ModelSettings,
    export_model,
)
from search_agent.search.deep_learn.objectives import (
    DISTANCE_BIN_MAX,
    DistanceMacroMAE,
    DistanceObjective,
    ObjectiveSettings,
    distance_weights,
    legal_move_ranking_loss,
)

VALIDATION_COST_MAE = "val/reachable_cost_mae"
type TensorBatch = tuple[Tensor, ...]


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
            language features and distance labels, without appended graph features.
        graph_revision: Name of the graph release used to produce the labels.
            "unrecorded" means that this origin is unknown. It is not inferred.
        embeddings_revision: Identifier for the encoder and settings that produced
            the word vectors. Use "unrecorded" if that information is unavailable.
        split_seed: Random seed for assigning groups to partitions and shuffling
            training rows. Keep this fixed when comparing different model seeds.
        structural_path: Optional file with additional graph features in the same
            row order as `path`. Its dataset hash must match. None adds no columns.
        examples_path: Optional profile_data.ExampleMetadata file with explicit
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
        workers: Number of additional DataLoader processes. Zero loads batches in
            the training process. Positive values keep those worker processes alive.

    Example:
        With `split_by="target"`, all examples whose target vector represents
        "apple" enter one partition, even if they have different source words.
    """

    path: Path = Path("search_agent/search/deep_learn/data/cost_approx_dataset.pt")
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
        source_batch_size: Number of source words in one distance matrix.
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
        model: Architecture and input-selection settings. See `models.ModelSettings`.
        objective: Rules for combining distance and reachability errors. See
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
    model: ModelSettings = Field(default_factory=ModelSettings)
    objective: ObjectiveSettings = Field(default_factory=ObjectiveSettings)
    test_after_fit: bool = False
    output_dir: Path = Path("search_agent/search/deep_learn/runs/baseline")
    checkpoint: Path | None = None

    @model_validator(mode="after")
    def require_evaluation_checkpoint(self) -> Self:
        """Reject evaluation without a saved Lightning checkpoint."""
        if self.mode in {"validate", "evaluate"} and self.checkpoint is None:
            raise ValueError("Validation/evaluation requires --checkpoint.")
        return self


def split_indices(
    features: Tensor,
    settings: DataSettings,
    seed: int,
    endpoint_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Assign complete groups to training, validation, and test partitions.

    Args:
        features: Base feature matrix, before graph columns or model input removal.
            Endpoint vectors and rule masks determine the grouping.
        settings: Grouping method and validation/test fractions. The file path and
            batch-loading options are not used by this function.
        seed: Seed for shuffling distinct groups before assigning partitions.
        endpoint_ids: Optional (rows, 2) source/target word IDs. When supplied,
            endpoint splits use these IDs, preserving distinct words even when
            their language vectors are identical.

    Returns:
        Three one-dimensional CPU tensors of original row indices, ordered as
        training, validation, and test. Each partition preserves original row order.
        Their union covers every input row once, with no group shared between them.

    Raises:
        ValueError: Fewer than three groups exist, or the requested fractions leave
            no training group. Each evaluation partition receives at least one group.
    """
    # Group rows before shuffling so an evaluation target/configuration cannot leak.
    columns = {
        "target": TARGET_EMBEDDING_COLUMNS,
        "source": COST_FEATURE_SLICES["current_embedding"],
        "configuration": GRAPH_SETTING_COLUMNS,
    }
    if endpoint_ids is not None and settings.split_by in {"source", "target"}:
        if (
            endpoint_ids.shape != (len(features), 2)
            or endpoint_ids.dtype != torch.int64
            or (endpoint_ids < 0).any()
        ):
            raise ValueError(
                "Endpoint identities must be nonnegative int64 source/target IDs."
            )
        _, groups = np.unique(
            endpoint_ids[:, int(settings.split_by == "target")].numpy(),
            return_inverse=True,
        )
    elif settings.split_by == "row":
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


class RankingExamples(Dataset[tuple[Tensor, ...]]):
    """Gather a training row and its legal-move comparison without duplicating storage.

    Attributes:
        dataset: Shared feature/label tensors from CostDataModule.
        indices: Original row IDs belonging to the training partition.
        partners: Original comparison row ID for every dataset row. Partners outside
            training must have been replaced with the row's own ID by the data module.
    """

    def __init__(
        self, dataset: TensorDataset, indices: Tensor, partners: Tensor
    ) -> None:
        """Retain shared storage and the already validated training comparison IDs."""
        self.dataset, self.indices, self.partners = dataset, indices, partners

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        """Return features/label followed by the partner's features/label."""
        row = int(self.indices[index])
        return (*self.dataset[row], *self.dataset[int(self.partners[row])])


class CostDataModule(LightningDataModule):
    """Load one dataset and provide the same partitions throughout a run.

    Graph columns are appended only after partitions are computed from the base
    features. `setup` checks the labels and optional graph-feature file before
    creating loaders. No database connection is needed.

    Attributes:
        settings: Dataset, partition, and loader options from `DataSettings`.
        seed: The value of `settings.split_seed`, shared by partitioning and loaders.
        shuffle_generator: PyTorch random generator used to reorder training rows.
            Its state is saved in full checkpoints so a resume continues that order.
        dataset: TensorDataset containing base/graph features and labels after setup.
            None before setup.
        structural_schema: Names of appended graph columns, in their stored order.
        partitions: Training, validation, and test subsets, or None before setup.
        indices: Their original dataset row indices, in the same order, or None
            before setup. These are also saved for later diagnostic comparisons.
        ranking: Whether training loaders must include legal-move comparison rows.
        ranking_partners: Validated comparison IDs restricted to the training
            partition, or None when ranking is disabled.
    """

    def __init__(self, settings: DataSettings, ranking: bool = False) -> None:
        """Store loading options and initialize reproducible row shuffling.

        Args:
            settings: Defines the input files, grouping seed, and loader behavior.
                Tensors are read later by `setup`, not during construction.
            ranking: Include partner examples during training. Requires explicit
                endpoint/comparison metadata. Evaluation loaders remain ordinary pairs.
        """
        super().__init__()
        self.settings, self.seed = settings, settings.split_seed
        self.ranking = ranking
        self.ranking_partners: Tensor | None = None
        self.shuffle_generator = torch.Generator().manual_seed(self.seed)
        self.dataset: TensorDataset | None = None
        self.structural_schema: tuple[str, ...] = ()
        self.partitions: (
            tuple[
                Subset[tuple[Tensor, ...]],
                Subset[tuple[Tensor, ...]],
                Subset[tuple[Tensor, ...]],
            ]
            | None
        ) = None
        self.indices: tuple[Tensor, Tensor, Tensor] | None = None

    def setup(self, stage: str | None = None) -> None:
        """Load and validate tensors once, then construct the three subsets.

        Args:
            stage: Lightning lifecycle stage. All stages share the same loaded tensors
                and indices. This implementation does not select different input files.

        Raises:
            ValueError: Features/labels contain nonfinite values, a negative label is
                not -1, graph columns belong to another dataset or have invalid shape,
                or validation contains no reachable pair. Dataset format checks in
                `MapCostDataset.load` can also reject the input file.
        """
        # Repeated Lightning setup calls must reuse exactly the same loaded rows.
        if self.partitions is not None:
            return
        dataset = MapCostDataset.load(self.settings.path)
        # Reject invalid numeric inputs before creating loaders or updating model
        # weights.
        if (
            not torch.isfinite(dataset.features).all()
            or not torch.isfinite(dataset.labels).all()
        ):
            raise ValueError("Dataset features and labels must be finite.")
        # Only nonnegative distances and the -1 unreachable marker have defined
        # meanings.
        if not (
            (dataset.labels >= 0) | (dataset.labels == dataset.SENTINEL_LABEL)
        ).all():
            raise ValueError(
                "Labels must be nonnegative distances or the unreachable sentinel."
            )
        # Choose partitions from base features before any graph columns are appended.
        metadata = None
        if self.settings.examples_path is not None:
            metadata = torch.load(self.settings.examples_path, weights_only=True)
            if metadata["dataset_sha256"] != sha256_file(self.settings.path):
                raise ValueError("Example identities belong to a different dataset.")
        self.indices = split_indices(
            dataset.features,
            self.settings,
            self.seed,
            metadata["node_pairs"] if metadata is not None else None,
        )
        features, labels = dataset.features, dataset.labels
        # Attach graph data only after verifying that it belongs to these exact dataset
        # rows.
        if self.settings.structural_path is not None:
            sidecar = torch.load(
                self.settings.structural_path, map_location="cpu", weights_only=True
            )
            if sidecar["dataset_sha256"] != sha256_file(self.settings.path):
                raise ValueError("Structural features belong to a different dataset.")
            extra = sidecar["features"]
            self.structural_schema = tuple(sidecar["schema"])
            if (
                extra.shape != (len(labels), len(self.structural_schema))
                or not torch.isfinite(extra).all()
            ):
                raise ValueError("Structural feature shape or values are invalid.")
            features = torch.cat((features, extra), dim=1)
        # Use the same combined tensors for all three saved, nonoverlapping partitions.
        self.dataset = TensorDataset(features, labels)
        training, validation, test = (
            Subset(self.dataset, indices.tolist()) for indices in self.indices
        )
        self.partitions = training, validation, test
        # A training comparison must share the goal/rules and cannot expose a held-out row.
        if self.ranking:
            if metadata is None:
                raise ValueError("Ranking requires explicit example metadata.")
            partners = metadata["ranking_partner"]
            if (
                partners.shape != labels.shape
                or partners.dtype != torch.int64
                or (partners < 0).any()
                or (partners >= len(labels)).any()
            ):
                raise ValueError("Ranking partner indices are invalid.")
            if not torch.equal(
                metadata["node_pairs"][:, 1], metadata["node_pairs"][partners, 1]
            ) or not torch.equal(
                dataset.features[:, GRAPH_SETTING_COLUMNS],
                dataset.features[partners, GRAPH_SETTING_COLUMNS],
            ):
                raise ValueError(
                    "Ranking partners must share the same target and game rules."
                )
            parents = metadata["ranking_parent"]
            paired = partners != torch.arange(len(labels))
            if (
                parents.shape != labels.shape
                or parents.dtype != torch.int64
                or (parents[paired] < 0).any()
                or not torch.equal(parents, parents[partners])
            ):
                raise ValueError(
                    "Ranking comparisons must name the same parent vertex."
                )
            is_training = torch.zeros(len(labels), dtype=torch.bool)
            is_training[self.indices[0]] = True
            self.ranking_partners = torch.where(
                is_training[partners], partners, torch.arange(len(labels))
            )
        # Checkpoint selection requires at least one reachable validation example.
        if not (labels[self.indices[1]] >= 0).any():
            raise ValueError("Validation requires reachable rows for model selection.")

    def training_labels(self) -> Tensor:
        """Expose training labels for objective weights, excluding evaluation rows."""
        if self.dataset is None or self.indices is None:
            raise RuntimeError("Call setup before requesting training labels.")
        return self.dataset.tensors[1][self.indices[0]]

    def _loader(
        self, partition: int, shuffle: bool = False
    ) -> DataLoader[tuple[Tensor, ...]]:
        """Build a loader for one stored partition without changing its membership.

        Args:
            partition: Index into `partitions`: 0 for training, 1 for validation, 2 for
                test.
            shuffle: Whether to reorder rows with the saved training shuffle generator.

        Returns:
            A DataLoader yielding feature matrices and aligned label vectors.

        Raises:
            RuntimeError: `setup` has not created the partitions.
        """
        if self.partitions is None:
            raise RuntimeError("Call setup before requesting a data loader.")
        # Gather partners only for the auxiliary training task, leaving evaluation unchanged.
        selected: Dataset[tuple[Tensor, ...]] = self.partitions[partition]
        if partition == 0 and self.ranking_partners is not None:
            if self.dataset is None or self.indices is None:
                raise RuntimeError("Ranking storage is not initialized.")
            selected = RankingExamples(
                self.dataset, self.indices[0], self.ranking_partners
            )
        return DataLoader(
            selected,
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
        """Restore the training loader's shuffle sequence from a full checkpoint.

        Args:
            state_dict: Mapping returned by state_dict, containing the shuffle_rng
                tensor.
                This restores row-order randomness, not network weights.
        """
        self.shuffle_generator.set_state(state_dict["shuffle_rng"])

    def train_dataloader(self) -> DataLoader[tuple[Tensor, ...]]:
        """Return shuffled training rows."""
        return self._loader(0, shuffle=True)

    def val_dataloader(self) -> DataLoader[tuple[Tensor, ...]]:
        """Return the complete fixed validation partition."""
        return self._loader(1)

    def test_dataloader(self) -> DataLoader[tuple[Tensor, ...]]:
        """Return the complete fixed test partition."""
        return self._loader(2)


class CostMetrics(nn.Module):
    """Accumulate whole-partition prediction errors and reachability decisions.

    Distance metrics use only labels >= 0. Classification includes all rows and
    predicts reachable when the logit is >= 0, equivalent to probability >= 0.5.
    Metrics are computed after all batches so short batches receive the correct
    weight. Undefined regression values are NaN. `metrics_json` writes them as null.

    Attributes:
        regression: Running absolute-error and squared-error statistics.
        r2: State for R², which compares squared error with a constant-mean predictor.
        macro_mae: Equal-weight average of error across observed distance groups.
            See `objectives.DistanceMacroMAE`.
        bias: Running mean of predicted distance minus true distance.
        reachable_count: Number of reachable examples accumulated so far.
        classification: Counts used for precision, recall, and specificity.
            Precision asks how many predicted reachable pairs are reachable. Recall
            asks how many reachable pairs are found. Specificity concerns unreachable
            pairs correctly classified as unreachable.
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
        self.macro_mae = DistanceMacroMAE()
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
        """Add one batch to the metric totals without retaining prediction gradients.

        Args:
            prediction: Distance estimates and reachability logits, one value per row.
            labels: Exact move counts, with -1 marking unreachable pairs. The row order
                must match `prediction`.
        """
        # Classification sees every example. The distance metric excludes unreachable
        # labels.
        reachable = labels >= 0
        self.macro_mae.update(prediction.cost, labels)
        self.classification.update(prediction.reachable_logit >= 0, reachable)
        self.reachable_count.update(reachable.sum())
        # Update regression totals only with real route lengths, not the -1 class
        # marker.
        if reachable.any():
            costs, targets = (
                prediction.cost[reachable].float(),
                labels[reachable].float(),
            )
            self.regression.update(costs, targets)
            self.r2.update(costs, targets)
            self.bias.update(costs - targets)

    def compute(self) -> dict[str, Tensor]:
        """Return named metrics over all accumulated rows.

        Regression reports MAE, R², and population standard deviation of distance
        residuals. With no reachable rows these are NaN. R² is also NaN with only one.
        Undefined classification precision/recall use the metrics' zero convention.
        Calling this method does not clear totals. Call `reset` before a new partition.
        """
        # Compute final partition statistics rather than averaging per-batch scores.
        count = self.reachable_count.compute()
        undefined = torch.full_like(count, float("nan"))
        result = self.classification.compute()
        # Recover residual spread from squared error and bias, or mark regression
        # undefined.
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
        result["distance_macro_mae"] = self.macro_mae.compute()
        result["reachable_rows"] = count
        return result

    def reset(self) -> None:
        """Clear states before the next validation or test pass."""
        for metric in (
            self.regression,
            self.macro_mae,
            self.r2,
            self.bias,
            self.reachable_count,
            self.classification,
        ):
            metric.reset()


class CostTask(LightningModule):
    """Connect a configured model and loss to Lightning's training lifecycle.

    Attributes:
        recipe: Optimizer, epoch, device, and randomness settings.
        identity: Dataset hashes, input-column names, and partition settings checked
            when a full checkpoint is loaded.
        model_settings: Settings used to build `model`.
        objective_settings: Settings used to build `loss`.
        model: `models.ExperimentModel` producing distance and reachability outputs.
        loss: `objectives.DistanceObjective` combining the two training errors.
        validation_metrics: Accumulated statistics for choosing a checkpoint.
        test_metrics: Separate statistics for final assessment. These do not select
            the checkpoint.
    """

    def __init__(
        self,
        recipe: TrainingSettings,
        identity: ExperimentIdentity,
        model_settings: ModelSettings | None = None,
        objective: ObjectiveSettings | None = None,
        weights: Tensor | None = None,
    ) -> None:
        """Construct the network, loss, and separate validation/test metric states.

        Args:
            recipe: Optimization recipe recorded in each checkpoint.
            identity: Exact inputs and partitions that the checkpoint must match.
            model_settings: Network settings, or None for `ModelSettings` defaults.
            objective: Loss settings, or None for `ObjectiveSettings` defaults.
            weights: Fixed weight for each distance bin, usually fitted by
                `objectives.distance_weights` using training labels only. None uses
                ones.
        """
        super().__init__()
        model_settings = model_settings or ModelSettings()
        objective = objective or ObjectiveSettings()
        weights = weights if weights is not None else torch.ones(DISTANCE_BIN_MAX + 1)
        self.model_settings, self.objective_settings = model_settings, objective
        self.save_hyperparameters(
            {
                "recipe": recipe.model_dump(mode="json"),
                "identity": identity.model_dump(mode="json"),
                "model_settings": model_settings.model_dump(mode="json"),
                "objective": objective.model_dump(mode="json"),
            }
        )
        self.recipe, self.identity = recipe, identity
        self.model = ExperimentModel(model_settings)
        self.loss = DistanceObjective(objective, weights)
        self.validation_metrics, self.test_metrics = CostMetrics(), CostMetrics()

    def forward(self, features: Tensor) -> CostPrediction:
        """Predict one distance and reachability logit for each input row.

        Args:
            features: Base columns in `COST_FEATURE_SLICES` order, followed by any graph
                columns in `ExperimentIdentity.structural_schema` order. Feature-removal
                settings are applied inside the model, not by the caller.

        Returns:
            `CostPrediction`, with both vectors aligned to the input rows.
        """
        return self.model(features)

    def training_step(self, batch: TensorBatch, batch_idx: int) -> Tensor:
        """Calculate a differentiable training loss for Lightning to optimize.

        Args:
            batch: Feature matrix and aligned distance labels for training rows.
            batch_idx: Zero-based batch number supplied by Lightning. Unused here.

        Returns:
            The combined scalar distance/reachability loss. Lightning performs the
            backward pass and optimizer update after this method returns.

        Raises:
            FloatingPointError: The loss is NaN or infinite.
        """
        features, labels = batch[:2]
        prediction = self(features)
        loss = self.loss(prediction, labels)
        # Compare actual neighbouring states without replacing globally calibrated distances.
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
        saved = checkpoint["hyper_parameters"]
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint hyperparameters are missing.")
        identity = ExperimentIdentity.model_validate(saved.get("identity"))
        if (
            ModelSettings.model_validate(saved.get("model_settings"))
            != self.model_settings
            or ObjectiveSettings.model_validate(saved.get("objective"))
            != self.objective_settings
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
            recipe = TrainingSettings.model_validate(saved.get("recipe"))
            if (
                recipe.model_dump(exclude={"accelerator"})
                != self.recipe.model_dump(exclude={"accelerator"})
                or identity.data.batch_size != self.identity.data.batch_size
            ):
                raise ValueError("Checkpoint training recipe or batch size differs.")


def sha256_file(path: Path) -> str:
    """Identify the complete contents of path without loading it into one bytes object.

    Args:
        path: Readable artifact file, such as a tensor dataset or graph-feature file.

    Returns:
        Hexadecimal SHA-256 digest used for content comparisons after files are moved.
    """
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def metrics_json(results: list[Mapping[str, float]]) -> str:
    """Encode named results while representing undefined numeric metrics as JSON null.

    Args:
        results: Lightning-style list of metric-name to float mappings. NaN and
            infinity become null. Finite values retain their numeric values.

    Returns:
        Indented JSON string suitable for saving in validation/test report files.
    """
    report = [
        {
            name: value if math.isfinite(value) else None
            for name, value in metrics.items()
        }
        for metrics in results
    ]
    return json.dumps(report, indent=2, allow_nan=False)


def run(settings: ExperimentSettings) -> list[Mapping[str, float]]:
    """Generate examples, fit a model, or evaluate a complete checkpoint.

    Args:
        settings: Complete operation description from `ExperimentSettings`.

    Returns:
        An empty list for generation, otherwise Lightning's list of named metrics.
        Training returns validation metrics unless `test_after_fit` is enabled.
        Explicit "validate"/"evaluate" modes return validation/test metrics.

    Side effects:
        Generation queries PostgreSQL and writes a dataset plus a JSON recipe.
        Training writes configuration, partition indices, Lightning checkpoints,
        metrics, and `candidate_model.pt` from the best validation checkpoint.
        Explicit evaluation loads a checkpoint and writes Lightning's usual logs.
        No operation promotes weights to the model used by the HTTP service.

    Raises:
        FileExistsError: Generation would overwrite a dataset, or fresh training
            would reuse an output directory without a checkpoint.
        ValueError: Dataset, feature schema, split, or checkpoint checks fail.
    """
    # Seed model/training randomness. Dataset partition randomness has its own setting.
    seed_everything(settings.training.seed, workers=True)
    # Category supervision and model outputs must describe the same training task.
    if bool(settings.model.distance_categories) != bool(
        settings.objective.distance_classification_weight
    ):
        raise ValueError(
            "Distance categories and their classification objective must be enabled together."
        )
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

    # Protect earlier experiment outputs unless the caller explicitly resumes a
    # checkpoint.
    if (
        settings.mode == "train"
        and settings.output_dir.exists()
        and settings.checkpoint is None
    ):
        raise FileExistsError(
            f"Use a new output directory or --checkpoint: {settings.output_dir}"
        )

    # Content hashes and settings identify the exact data and evaluation partition.
    data = CostDataModule(settings.data, ranking=settings.objective.ranking_weight > 0)
    data.setup()
    identity = ExperimentIdentity(
        dataset_sha256=sha256_file(settings.data.path),
        data=settings.data,
        structural_sha256=sha256_file(settings.data.structural_path)
        if settings.data.structural_path
        else None,
        structural_schema=data.structural_schema,
        feature_count=COST_FEATURE_COUNT + len(data.structural_schema),
        examples_sha256=sha256_file(settings.data.examples_path)
        if settings.data.examples_path
        else None,
    )
    # Require the architecture's appended input width to match the verified graph
    # schema.
    if settings.model.structural_width != len(data.structural_schema):
        raise ValueError("Model structural width does not match the sidecar schema.")
    # Fit optional distance weights using training labels only, then construct the task.
    task = CostTask(
        settings.training,
        identity,
        settings.model,
        settings.objective,
        distance_weights(data.training_labels(), settings.objective),
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    # Record the recipe and original row memberships before a new fit starts.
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
    # Optional early stopping uses the same validation MAE as checkpoint selection.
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
        enable_progress_bar=False,
    )
    # Explicit evaluation loads a checkpoint without entering the weight-update loop.
    if settings.mode == "validate":
        return trainer.validate(task, datamodule=data, ckpt_path=settings.checkpoint)
    if settings.mode == "evaluate":
        return trainer.test(task, datamodule=data, ckpt_path=settings.checkpoint)
    # Train, then reload the best validation checkpoint before reporting or exporting.
    trainer.fit(task, datamodule=data, ckpt_path=settings.checkpoint)
    validation_results = trainer.validate(task, datamodule=data, ckpt_path="best")
    results = (
        trainer.test(task, datamodule=data, ckpt_path="best")
        if settings.test_after_fit
        else validation_results
    )

    # Export architecture settings and tensors so inference never needs Lightning.
    export_model(task.model, settings.output_dir / "candidate_model.pt")
    settings.output_dir.joinpath("identity.json").write_text(
        identity.model_dump_json(indent=2)
    )
    settings.output_dir.joinpath(
        "test_metrics.json" if settings.test_after_fit else "validation_metrics.json"
    ).write_text(metrics_json(results))
    return results


if __name__ == "__main__":
    # Pydantic validates command-line values before any dataset or model is opened.
    run(CliApp.run(ExperimentSettings))
