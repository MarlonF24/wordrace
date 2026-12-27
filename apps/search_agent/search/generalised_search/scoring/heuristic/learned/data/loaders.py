"""Validate saved examples, keep related words together, and build training loaders.

Partition membership is fixed before graph columns are appended. Comparison rows
remain inside training, and saved generator state permits reproducible resume."""

from __future__ import annotations

import numpy as np
import torch
from lightning import LightningDataModule
from search_agent.search.contracts import EdgeDirection
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.storage import (
    MapCostDataset,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_SLICES,
    GRAPH_SETTING_COLUMNS,
    TARGET_EMBEDDING_COLUMNS,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    DataSettings,
)
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset


def equivalent_query_groups(features: Tensor, endpoint_ids: Tensor) -> np.ndarray:
    """Group inverse-equivalent directed queries and symmetric union queries.

    Keys include word form and exact field/POS masks. Outgoing (a, b) equals
    incoming (b, a); union traversal identifies either ordering of its endpoints.
    Only identities and rule flags participate, never labels or model features.
    """
    # Read the one-hot direction independently of every other rule flag.
    directions = features[
        :, COST_FEATURE_SLICES[FeatureGroup.TRAVERSAL_DIRECTION]
    ].numpy()
    if not np.isin(directions, (0, 1)).all() or not (directions.sum(axis=1) == 1).all():
        raise ValueError("Every example requires exactly one traversal-direction flag.")
    direction_ids = directions.argmax(axis=1)
    order = tuple(EdgeDirection)
    incoming = direction_ids == order.index(EdgeDirection.INCOMING)
    union = direction_ids == order.index(EdgeDirection.BIDIRECTIONAL)

    # Normalize inverse and symmetric tasks without changing the saved endpoint identities.
    endpoints = endpoint_ids.numpy().copy()
    endpoints[incoming] = endpoints[incoming, ::-1]
    endpoints[union] = np.sort(endpoints[union], axis=1)
    rules = features[
        :,
        slice(
            GRAPH_SETTING_COLUMNS.start,
            COST_FEATURE_SLICES[FeatureGroup.TRAVERSAL_DIRECTION].start,
        ),
    ].numpy()
    if not np.isin(rules, (0, 1)).all():
        raise ValueError("Example word-form and field/POS flags must be binary.")
    keys = np.column_stack((endpoints, rules, union))
    return np.unique(keys, axis=0, return_inverse=True)[1]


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
        No target group crosses partitions. Inverse-equivalent rows are excluded
        from lower-priority partitions, preferring test, validation, then training.

    Raises:
        ValueError: Fewer than three groups exist, or the requested fractions leave
            no training group. Each evaluation partition receives at least one group.
    """
    # Group rows before shuffling so an evaluation target/configuration cannot leak.
    columns = {
        "target": TARGET_EMBEDDING_COLUMNS,
        "source": COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING],
        "configuration": GRAPH_SETTING_COLUMNS,
    }

    # Use persisted endpoint IDs when partitions must isolate complete source or target groups.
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

    # Require enough distinct groups to populate all three partitions.
    if group_count < 3:
        raise ValueError("Splitting requires at least three distinct groups.")

    # Assign whole groups and leave a nonempty training partition.
    order = np.random.default_rng(seed).permutation(group_count)
    validation_count = max(1, int(group_count * settings.validation_fraction))
    test_count = max(1, int(group_count * settings.test_fraction))

    # Reserve at least one group for fitting after assigning evaluation fractions.
    if validation_count + test_count >= group_count:
        raise ValueError("Split fractions leave no training groups.")
    partition = np.zeros(group_count, dtype=np.int8)
    partition[order[:validation_count]] = 1
    partition[order[validation_count : validation_count + test_count]] = 2
    row_partitions = partition[groups]
    retained = np.ones(len(features), dtype=bool)

    # Remove equivalent tasks across partitions without moving the chosen endpoint groups.
    if endpoint_ids is not None:
        # Preserve target assignments while excluding equivalent queries from less held-out sets.
        equivalent = equivalent_query_groups(features, endpoint_ids)
        priority = np.zeros(int(equivalent.max()) + 1, dtype=np.int8)
        np.maximum.at(priority, equivalent, row_partitions)
        retained = row_partitions == priority[equivalent]
        if (~retained).any():
            print(
                f"Excluded {int((~retained).sum())} equivalent queries across partitions."
            )
    training, validation, test = (
        torch.from_numpy(np.flatnonzero((row_partitions == index) & retained))
        for index in range(3)
    )

    # Reject exclusions that would remove an entire required partition.
    if not all(len(indices) for indices in (training, validation, test)):
        raise ValueError("Equivalent-query exclusion leaves an empty partition.")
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
        # Only nonnegative costs and the -1 unreachable marker have defined
        # meanings.
        if not (
            (dataset.labels >= 0) | (dataset.labels == dataset.SENTINEL_LABEL)
        ).all():
            raise ValueError(
                "Labels must be nonnegative costs or the unreachable sentinel."
            )
        # Choose partitions from base features before any graph columns are appended.
        metadata = None
        if self.settings.examples_path is not None:
            metadata = torch.load(self.settings.examples_path, weights_only=True)

            # Verify that saved endpoint identities describe these exact dataset bytes.
            if metadata["dataset_sha256"] != sha256_file(self.settings.path):
                raise ValueError("Example identities belong to a different dataset.")
        self.indices = split_indices(
            dataset.features,
            self.settings,
            self.seed,
            metadata["node_pairs"] if metadata is not None else None,
        )
        # Restrict fitting rows while keeping the same target-held-out assessment rows.
        training, validation, test = self.indices
        if self.settings.training_cohorts is not None:
            if metadata is None or "kinds" not in metadata:
                raise ValueError(
                    "Training-cohort selection requires source-group metadata."
                )
            allowed = torch.tensor(
                [int(kind) for kind in self.settings.training_cohorts]
            )
            training = training[torch.isin(metadata["kinds"][training], allowed)]

        # Apply the fitting-row allowance after the immutable evaluation partitions are chosen.
        if (
            self.settings.max_training_rows is not None
            and len(training) > self.settings.max_training_rows
        ):
            order = torch.randperm(
                len(training), generator=torch.Generator().manual_seed(self.seed)
            )
            training = training[order[: self.settings.max_training_rows]].sort().values

        # Reject a training selection that cannot supply any fitting examples.
        if not len(training):
            raise ValueError("Training filters leave no fitting rows.")
        self.indices = training, validation, test
        features, labels = dataset.features, dataset.labels
        # Attach graph data only after verifying that it belongs to these exact dataset
        # rows.
        if self.settings.structural_path is not None:
            sidecar = torch.load(
                self.settings.structural_path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )

            # Verify that structural rows were prepared for this exact dataset generation.
            if sidecar["dataset_sha256"] != sha256_file(self.settings.path):
                raise ValueError("Structural features belong to a different dataset.")
            extra = sidecar["features"]
            self.structural_schema = tuple(sidecar["schema"])

            # Require one finite structural row per label in the declared column layout.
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

            # Require an integer partner index for every saved example.
            if (
                partners.shape != labels.shape
                or partners.dtype != torch.int64
                or (partners < 0).any()
                or (partners >= len(labels)).any()
            ):
                raise ValueError("Ranking partner indices are invalid.")

            # Keep ranking comparisons within the same target and rule configuration.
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

            # Mask inverse-equivalent comparisons that would expose a held-out query.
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

        # Require completed setup before exposing the labels used to fit the model.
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

        # Require completed setup before constructing a partition loader.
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
