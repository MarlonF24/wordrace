"""Save, load and describe finite feature/label tensors with an explicit format.

Dataset files retain their version, kind and named feature schema. Descriptions
report finite values and unreachable labels separately. Generation is implemented in data.route_examples; storage performs no database reads.
"""

from __future__ import annotations

from collections.abc import Sequence, Sized
from pathlib import Path
from typing import ClassVar, Literal, NamedTuple, Self, cast, overload

import numpy as np
import torch
from jaxtyping import Float
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, NonNegativeInt
from torch.utils.data import (
    BatchSampler,
    Dataset,
    RandomSampler,
    SequentialSampler,
)

from ..features.schema import (
    COST_FEATURE_COUNT,
    UNREACHABLE_COST_LABEL,
    CostFeatureBatch,
    CostLabelBatch,
    InputSchema,
)

# Generic storage describes batch shape independently of any sampling implementation.
type FeatureBatch = Float[torch.Tensor, "batch_size n_features"]
"""Floating-point feature rows with one column per model input."""
type LabelBatch = Float[torch.Tensor, " batch_size"]
"""Floating-point labels aligned with feature rows."""


def make_index_batch_sampler(
    data_source: Sized,
    batch_size: int,
    shuffle: bool = True,
    drop_last: bool = False,
    generator: torch.Generator | None = None,
) -> BatchSampler:
    """Group row indices local to this dataset or subset into bounded batches."""
    # Index the supplied object so subset rows retain their own coordinate system.
    sampler = (
        RandomSampler(data_source, generator=generator)
        if shuffle
        else SequentialSampler(data_source)
    )
    return BatchSampler(sampler, batch_size, drop_last)


DATASET_FORMAT_VERSION = 3
"""Version of the saved dataset archive layout checked when loading."""


class DatasetArchive(BaseModel):
    """Validate the metadata and tensor containers in one finite dataset file."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")
    kind: str
    """Dataset contract identifier, such as cost_approximation."""
    format_version: Literal[3] = 3
    """Version of the serialized dataset layout."""
    features: torch.Tensor
    """Feature tensor containing one row per example."""
    labels: torch.Tensor
    """Labels in the same example order as features."""
    feature_count: NonNegativeInt
    """Expected number of numerical columns in each feature row."""
    input_schema: InputSchema | None
    """Ordered feature meaning recorded with the tensors, or None when unspecified."""


class NumericStats(NamedTuple):
    """Summarize numeric values while separating NaN and infinity from usable data."""

    value_count: int
    """Total number of tensor values, after flattening all dimensions."""
    finite_count: int
    """Number of values that are neither NaN nor infinite."""
    nonfinite_count: int
    """Remaining values excluded from numeric calculations."""
    min: float | None
    """Smallest finite value, or None when no finite values exist."""
    max: float | None
    """Largest finite value, or None when no finite values exist."""
    mean: float | None
    """Arithmetic mean of finite values, or None for an empty finite set."""
    std: float | None
    """Sample standard deviation (n-1 denominator), with 0 for one finite value
    and None for none. This differs from population residual deviation in
    `training.CostMetrics`."""
    quantiles: dict[float, float]
    """Finite-value cutoffs keyed by fractions such as 0.5 for the median.
    Empty when no finite values exist."""


class LabelDescription(NamedTuple):
    """Report label values and optionally separate a special class marker.

    A sentinel is a label value with a special meaning rather than an ordinary
    numeric target. For cost datasets, -1 means unreachable.
    """

    stats: NumericStats
    """Numeric summary of all labels, including any sentinel value."""
    sentinel_label: float | None = None
    """Special marker being counted, or None if none is configured."""
    sentinel_count: int | None = None
    """Number of labels equal to the marker, or None without one."""
    sentinel_ratio: float | None = None
    """Fraction of all labels equal to the marker. Zero for an empty
    dataset, or None when no marker is configured."""
    non_sentinel: NumericStats | None = None
    """Numeric summary excluding the special marker, or None when
    no marker is configured."""


class FeatureDescription(NamedTuple):
    """Describe the size and numeric validity of a complete feature tensor."""

    shape: tuple[int, ...]
    """All tensor dimensions, normally (examples, feature_count)."""
    feature_count: int
    """Number of feature columns in each example."""
    finite_count: int
    """Number of individual numeric values that are finite."""
    nonfinite_count: int
    """Number of NaN or infinite values, counted across all rows
    and columns. These are value counts, not counts of affected examples."""


class TensorDatasetDescription(NamedTuple):
    """Combine dataset identity, size, and optional numeric diagnostics."""

    kind: str
    """Dataset-type identifier written by MapTensorDataset.save, such as
    cost_approximation. It distinguishes different feature/label contracts."""
    examples: int
    """Number of feature/label rows."""
    feature_count: int
    """Number of input values per example."""
    labels: LabelDescription
    """Numeric and optional sentinel-class summary from LabelDescription."""
    features: FeatureDescription | None = None
    """Full feature-tensor validity summary, or None when that potentially
    expensive scan was not requested."""


type TensorSample = tuple[Float[torch.Tensor, " n_features"], Float[torch.Tensor, ""]]
"""One feature vector paired with its scalar label."""
type TensorIndexBatch = Sequence[int] | slice | torch.Tensor | np.ndarray
"""Row indices or a slice used to fetch a batch from a tensor dataset."""


def describe_numeric_tensor(values: torch.Tensor) -> NumericStats:
    """Summarize finite values and count excluded non-finite values.

    Args:
        values: Floating-point tensor to inspect. Nonfinite values are counted
            separately and excluded from means, deviation, and quantiles.

    Returns:
        Count, moment, and quantile statistics computed on finite values only.
    """
    flat_values = values.detach().cpu().reshape(-1)
    finite_values = flat_values[torch.isfinite(flat_values)]
    value_count = flat_values.numel()
    finite_count = finite_values.numel()
    nonfinite_count = value_count - finite_count
    # Empty finite sets cannot provide numeric moments or quantiles.
    if finite_count == 0:
        return NumericStats(
            value_count=value_count,
            finite_count=finite_count,
            nonfinite_count=nonfinite_count,
            min=None,
            max=None,
            mean=None,
            std=None,
            quantiles={},
        )

    quantile_points = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
    # Quantiles stay in one dict so callers can choose the cutoffs they need.
    quantiles = torch.quantile(
        finite_values, torch.tensor(quantile_points, dtype=finite_values.dtype)
    )
    # Torch computes each pair of reductions together while retaining sample deviation.
    minimum, maximum = torch.aminmax(finite_values)
    deviation, mean = torch.std_mean(finite_values, correction=int(finite_count > 1))
    return NumericStats(
        value_count=value_count,
        finite_count=finite_count,
        nonfinite_count=nonfinite_count,
        min=float(minimum),
        max=float(maximum),
        mean=float(mean),
        std=float(deviation),
        quantiles={
            point: float(value)
            for point, value in zip(quantile_points, quantiles, strict=True)
        },
    )


class MapTensorDataset[TF: FeatureBatch, TL: LabelBatch](Dataset[TensorSample]):
    """Store aligned feature and label tensors with row or batch indexing.

    Example:
        dataset[3] returns one feature vector and one label. dataset[2:5] returns
        three feature rows and their three labels without per-row collation.
    """

    INPUT_SCHEMA: ClassVar[InputSchema | None] = None
    """Expected input layout for this dataset class, or None when subclasses define it."""
    KIND = "base_map_dataset"
    """Dataset-type identifier checked when reading a saved tensor file.
    Subclasses provide their own value when their feature contract differs."""
    SENTINEL_LABEL: float | None = None
    """Optional special label value, such as -1 for unreachable.
    Summary/plot methods use it by default. None treats all labels numerically."""

    @classmethod
    def validate_feature_count(cls, feature_count: int) -> None:
        """Check whether this dataset type accepts the supplied column count.

        Args:
            feature_count: Width of the feature matrix being constructed or loaded.

        The base implementation accepts any width. Subclasses such as MapCostDataset
        reject widths that do not match their fixed feature layout.
        """

    def __init__(self, features: TF, labels: TL):
        """Store feature and label tensors with a shared first dimension.

        Args:
            features: Feature matrix whose first dimension indexes examples.
            labels: Label vector aligned with ``features``.
        """
        # Check row alignment and matrix width before converting tensors to model dtype.
        if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
            raise ValueError(
                "Features must be a matrix aligned with a one-dimensional label vector."
            )
        self.validate_feature_count(features.shape[1])

        # Persist tensors in the dtype expected by PyTorch modules and losses.
        self.features: TF = cast(TF, features.to(dtype=torch.float32))
        """Float32 matrix (examples, feature_columns)."""
        self.labels: TL = cast(TL, labels.to(dtype=torch.float32))
        """Float32 labels aligned to the first dimension of features."""

    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        return self.features.shape[0]

    @overload
    def __getitem__(self, index: int) -> TensorSample:
        """Return one feature/label sample for an integer index."""

    @overload
    def __getitem__(self, index: TensorIndexBatch) -> tuple[TF, TL]:
        """Return a feature/label batch for batched tensor-compatible indices."""

    def __getitem__(
        self, index: int | TensorIndexBatch
    ) -> TensorSample | tuple[TF, TL]:
        """Return one sample for an integer index or one batch for batched indices."""
        features = self.features[index]
        labels = self.labels[index]
        if isinstance(index, int):
            return features, labels
        return cast(tuple[TF, TL], (features, labels))

    def make_index_batch_sampler(
        self,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
    ) -> BatchSampler:
        """Group indices belonging to this dataset for direct tensor slicing.

        Args:
            batch_size: Maximum number of rows selected in one group.
            shuffle: Randomize row order instead of reading rows sequentially.
            drop_last: Omit the final group if it has fewer than batch_size rows.
            generator: Optional PyTorch generator controlling shuffled order.

        Returns:
            The sampler defined by the module-level `make_index_batch_sampler`. When a
            DataLoader reads a Subset instead, construct that sampler for the Subset.
        """
        return make_index_batch_sampler(self, batch_size, shuffle, drop_last, generator)

    def describe_labels(self, sentinel_label: float | None = None) -> LabelDescription:
        """Return label statistics and optional sentinel balance.

        Args:
            sentinel_label: Optional class marker to count separately from
                ordinary numeric targets. Defaults to the dataset class marker.

        Returns:
            Full-label statistics and, when a sentinel exists, separate
            sentinel/non-sentinel balance information.
        """
        # Choose the dataset's marker by default, then summarize all label values first.
        label_sentinel = (
            self.SENTINEL_LABEL if sentinel_label is None else sentinel_label
        )
        labels = self.labels.detach().cpu()
        stats = describe_numeric_tensor(labels)
        if label_sentinel is None:
            return LabelDescription(stats=stats)

        # Sentinel labels are valid class markers, but excluded from ordinary
        # numeric target statistics when a dataset declares one.
        sentinel_mask = labels == label_sentinel
        sentinel_count = int(sentinel_mask.sum())
        label_count = labels.numel()
        return LabelDescription(
            stats=stats,
            sentinel_label=label_sentinel,
            sentinel_count=sentinel_count,
            sentinel_ratio=sentinel_count / label_count if label_count > 0 else 0.0,
            non_sentinel=describe_numeric_tensor(labels[~sentinel_mask]),
        )

    def describe_features(self) -> FeatureDescription:
        """Return feature tensor shape and finite-value health checks."""
        # Feature scans are intentionally separate from label scans because they
        # can be large and are optional in describe().
        finite_feature_count = int(torch.isfinite(self.features).sum())
        feature_value_count = self.features.numel()
        return FeatureDescription(
            shape=tuple(self.features.shape),
            feature_count=self.features.shape[1],
            finite_count=finite_feature_count,
            nonfinite_count=feature_value_count - finite_feature_count,
        )

    def describe(
        self,
        sentinel_label: float | None = None,
        include_features: bool = False,
    ) -> TensorDatasetDescription:
        """Return a typed dataset summary.

        Args:
            sentinel_label: Optional label value to count as a class marker.
            include_features: Whether to scan the feature matrix for finite
                values. This is optional because large datasets can be costly.

        Returns:
            Dataset kind, example count, feature count, label summary, and
            optional feature health summary.
        """
        return TensorDatasetDescription(
            kind=self.KIND,
            examples=len(self),
            feature_count=self.features.shape[1],
            labels=self.describe_labels(sentinel_label),
            features=self.describe_features() if include_features else None,
        )

    def plot_label_distribution(
        self,
        sentinel_label: float | None = None,
        bins: int = 40,
        path: Path | None = None,
        show: bool = True,
    ) -> Figure:
        """Plot ordinary numeric labels separately from any special class marker.

        Args:
            sentinel_label: Marker to separate from numeric targets. None uses the
                dataset's SENTINEL_LABEL. When no marker exists, show one histogram.
            bins: Number of histogram intervals for ordinary labels.
            path: Optional image destination. An existing image may be overwritten.
                The parent directory must exist.
            show: Display the figure through matplotlib when True. False still returns
                the figure and saves it when a path is supplied.

        Returns:
            Matplotlib Figure. With a marker, it contains a target histogram and a bar
            chart comparing marker/non-marker counts. Otherwise it has one histogram.
        """
        import matplotlib.pyplot as plt

        label_sentinel = (
            self.SENTINEL_LABEL if sentinel_label is None else sentinel_label
        )
        labels = self.labels.detach().cpu()
        histogram_figure_size = (10.0, 4.0)
        diagnostic_figure_size = (12.0, 4.0)
        subplot_row_count = 1
        subplot_column_count = 2
        center_position = 0.5

        # Datasets without sentinel labels get a plain target histogram.
        if label_sentinel is None:
            figure, axis = plt.subplots(figsize=histogram_figure_size)
            axis.hist(labels.numpy(), bins=bins)
            axis.set_title(f"{self.KIND} labels")
            axis.set_xlabel("label")
            axis.set_ylabel("count")
        else:
            # Sentinel datasets show numeric targets and class balance separately.
            sentinel_mask = labels == label_sentinel
            non_sentinel_labels = labels[~sentinel_mask]
            figure, (hist_axis, balance_axis) = plt.subplots(
                subplot_row_count,
                subplot_column_count,
                figsize=diagnostic_figure_size,
            )
            if non_sentinel_labels.numel() > 0:
                hist_axis.hist(non_sentinel_labels.numpy(), bins=bins)
            else:
                hist_axis.text(
                    center_position,
                    center_position,
                    "no non-sentinel labels",
                    ha="center",
                    va="center",
                )
            hist_axis.set_title("non-sentinel labels")
            hist_axis.set_xlabel("label")
            hist_axis.set_ylabel("count")

            sentinel_count = int(sentinel_mask.sum())
            non_sentinel_count = labels.numel() - sentinel_count
            balance_axis.bar(
                ["non-sentinel", f"sentinel {label_sentinel:g}"],
                [non_sentinel_count, sentinel_count],
            )
            balance_axis.set_title("label class balance")
            balance_axis.set_ylabel("count")
            figure.suptitle(f"{self.KIND} label diagnostics")

        figure.tight_layout()
        if path is not None:
            figure.savefig(Path(path), bbox_inches="tight")
        if show:
            plt.show()
        return figure

    def save(self, path: Path) -> None:
        """Persist tensors and compatibility metadata for map-style loading.

        Args:
            path: Output file path. Parent directories are created when needed.
        """
        # Write tensors together with the format and width information needed to reject
        # wrong files.
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        archive = DatasetArchive(
            kind=self.KIND,
            features=self.features,
            labels=self.labels,
            feature_count=self.features.shape[1],
            input_schema=self.INPUT_SCHEMA,
        )
        torch.save(archive.model_dump(), save_path)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load a persisted tensor map dataset.

        Args:
            path: File created by ``save``.

        Returns:
            Dataset instance containing the saved features and labels.
        """
        payload = DatasetArchive.model_validate(
            torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
        )
        # Reject metadata mismatches before exposing tensors to training or diagnostics.
        if payload.kind != cls.KIND:
            raise ValueError(
                f"Expected dataset kind {cls.KIND!r}, got {payload.kind!r}."
            )
        if (
            payload.features.ndim != 2
            or payload.feature_count != payload.features.shape[1]
        ):
            raise ValueError("Stored feature count does not match the feature matrix.")
        cls.validate_feature_count(payload.feature_count)
        if cls.INPUT_SCHEMA is not None:
            if payload.input_schema is None:
                raise ValueError("Cost datasets require a named input schema.")
            payload.input_schema.require_layout(0)
        # Serialization erases generic tensor annotations; validated dimensions above
        # and the constructor restore the dataset's declared feature/label contract.
        return cls(cast(TF, payload.features), cast(TL, payload.labels))


class MapCostDataset(MapTensorDataset[CostFeatureBatch, CostLabelBatch]):
    """Store base word-pair feature rows and exact traversal-cost labels.

    InputSchema owns column meanings. Labels are nonnegative minimum move costs,
    or UNREACHABLE_COST_LABEL when no route exists in the exported graph.
    Endpoint identities and ranking relationships are stored in examples.pt.
    Generation belongs exclusively to data.route_examples.
    """

    KIND = "cost_approximation"
    """Saved dataset identifier for remaining-path-cost examples."""
    SENTINEL_LABEL = UNREACHABLE_COST_LABEL
    """Negative label marking unreachable pairs rather than a numeric path cost."""
    INPUT_SCHEMA: ClassVar[InputSchema | None] = InputSchema()
    """Base feature layout required by remaining-path-cost examples."""

    @classmethod
    def validate_feature_count(cls, feature_count: int) -> None:
        """Reject base tensors whose width differs from the shared input layout."""
        if feature_count != COST_FEATURE_COUNT:
            raise ValueError(
                f"{cls.KIND} requires {COST_FEATURE_COUNT} features, got {feature_count}."
            )
