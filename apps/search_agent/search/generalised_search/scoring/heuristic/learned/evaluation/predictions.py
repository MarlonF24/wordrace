"""Compare two selected candidates on their saved validation rows.

This diagnostic writes predictions and errors by cost, game settings, and
graph-identity coverage. It never evaluates the test partition or selects a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from scipy.stats import bootstrap
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
    load_model,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    ExperimentIdentity,
)
from torch import Tensor


def mean_error_difference(
    group_sums: np.ndarray, group_counts: np.ndarray, axis: int = -1
) -> np.ndarray:
    """Compute the error difference per row after sampling complete groups.

    Each sample includes a group's total error difference and its number of rows.
    Summing both before division preserves the influence of differently sized groups.
    SciPy supplies the resampling axis when evaluating multiple samples together.
    """
    return group_sums.sum(axis=axis) / group_counts.sum(axis=axis)


def grouped_error_interval(
    differences: np.ndarray, groups: np.ndarray
) -> tuple[float, float]:
    """Estimate a 95% percentile interval by resampling complete held-out groups.

    Args:
        differences: Candidate absolute error minus baseline absolute error for
            each reachable example. Negative values favor the candidate.
        groups: Group identity for each example, in the same row order.

    Resampling uses 2000 draws and seed 42. Batches of 64 bound temporary memory.
    One group gives a constant interval because between-group variation is unknown.
    Empty or differently sized inputs raise ValueError.
    """
    # Collapse rows into paired totals and counts so entire groups stay together.
    if differences.ndim != 1 or groups.shape != differences.shape or not len(groups):
        raise ValueError(
            "The interval requires aligned, nonempty error and group vectors."
        )
    _, indices = np.unique(groups, return_inverse=True)
    sums = np.bincount(indices, weights=differences)
    counts = np.bincount(indices)
    if len(counts) == 1:
        value = float(differences.mean())
        return value, value

    # Keep the original percentile method while delegating resampling to SciPy.
    interval = bootstrap(
        (sums, counts),
        mean_error_difference,
        paired=True,
        vectorized=True,
        n_resamples=2000,
        batch=64,
        method="percentile",
        rng=np.random.default_rng(42),
    ).confidence_interval
    return float(interval.low), float(interval.high)


class EvaluationSettings(BaseSettings):
    """Locate two runs whose predictions should be compared on the same rows.

    Attributes:
        baseline_dir: Completed language-only run with candidate_model.pt,
            identity.json, and split_indices.pt. It must not use a graph sidecar.
        candidate_dir: Completed run to compare with that baseline. It may include
            graph features, but must have identical saved validation indices.
        dataset: Local location of the original base tensor dataset. Its contents
            must match both saved hashes. Its path can differ from training paths.
        structural_path: Candidate's exact graph-feature file, or None for a
            language-only candidate. Its content hash must match the candidate run.
        output_dir: Directory receiving validation predictions, grouped error CSVs,
            comparison.json, and the cost-prediction plot. Existing files of
            those names are overwritten.
        batch_size: Maximum number of validation examples predicted together.
        device: CPU or CUDA device used for prediction. This does not change which
            validation examples are evaluated.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    baseline_dir: Path
    candidate_dir: Path
    dataset: Path
    structural_path: Path | None = None
    output_dir: Path
    batch_size: PositiveInt = 512
    device: Literal["cpu", "cuda"] = "cpu"


@torch.inference_mode()
def predict_validation(
    run_dir: Path,
    features: Tensor,
    indices: Tensor,
    structural_features: Tensor | None,
    settings: EvaluationSettings,
) -> np.ndarray:
    """Predict specified validation rows without copying the complete input matrix.

    Args:
        run_dir: Run containing the prediction-only candidate_model.pt bundle.
        features: Base dataset feature matrix in `COST_FEATURE_SLICES` order.
        indices: Original row IDs from the saved validation partition, in desired
            output order. The caller verifies their identity before this helper runs.
        structural_features: Additional graph matrix in the same original row order,
            or None when this model has no graph columns.
        settings: Prediction batch size and device. Other comparison paths are unused.

    Returns:
        NumPy matrix with one row per requested index: predicted cost in column
        zero and sigmoid reachability probability in column one. No model weights
        or labels are updated. Dropout is disabled by the bundle loader.
    """
    model = load_model(run_dir / "candidate_model.pt", torch.device(settings.device))
    predictions = []
    for batch in indices.split(settings.batch_size):
        values = features[batch]
        if structural_features is not None:
            values = torch.cat((values, structural_features[batch]), dim=1)
        output = model(values.to(settings.device))
        predictions.append(
            torch.stack((output.cost, output.reachable_logit.sigmoid()), dim=1).cpu()
        )
    return torch.cat(predictions).numpy()


def compare_validation(settings: EvaluationSettings) -> None:
    """Compare two runs on their saved validation rows and write diagnostics.

    Args:
        settings: Paths, candidate sidecar, output directory, and prediction options.

    Verifies dataset hashes and identical validation indices before predicting.
    Outputs preserve row IDs and labels, then group reachable-cost errors by
    true cost, raw/lemma mode, enabled field/POS counts, and optional endpoint
    identity coverage. Classification probabilities are retained in the Parquet.

    The reported interval resamples complete held-out groups 2000 times with seed
    42. It estimates the candidate-minus-baseline MAE difference. Negative values
    favor the candidate. It remains exploratory because model selection uses these
    same validation rows. Neither test indices nor test predictions are evaluated.

    Raises:
        ValueError: Input identities differ, validation indices do not match, the
            baseline uses graph columns, or the candidate's sidecar is missing/wrong.
    """
    # Saved indices and content hashes make copied runs independent of server paths.
    indices = []
    identities = []
    dataset_hash = sha256_file(settings.dataset)
    for run_dir in (settings.baseline_dir, settings.candidate_dir):
        identity = ExperimentIdentity.model_validate_json(
            (run_dir / "identity.json").read_text()
        )
        if identity.dataset_sha256 != dataset_hash:
            raise ValueError("An evaluated run belongs to a different dataset.")
        identities.append(identity)
        indices.append(torch.load(run_dir / "split_indices.pt", weights_only=True)[1])
    if not torch.equal(*indices):
        raise ValueError("Paired comparison requires identical validation indices.")
    if identities[0].structural_sha256 is not None:
        raise ValueError("Choose a language-only run as the baseline.")
    sidecar = None
    if settings.structural_path is not None:
        if sha256_file(settings.structural_path) != identities[1].structural_sha256:
            raise ValueError(
                "The candidate sidecar differs from its training artifact."
            )
        sidecar = torch.load(settings.structural_path, weights_only=True, mmap=True)
    elif identities[1].structural_sha256 is not None:
        raise ValueError("The candidate requires its structural sidecar.")

    # Load original columns with memory mapping and append graph columns per batch.
    data = torch.load(settings.dataset, weights_only=True, mmap=True)
    features, labels = data["features"], data["labels"]
    rows = indices[0]
    predictions = [
        predict_validation(settings.baseline_dir, features, rows, None, settings),
        predict_validation(
            settings.candidate_dir,
            features,
            rows,
            sidecar["features"] if sidecar else None,
            settings,
        ),
    ]
    frame = pl.DataFrame(
        {
            "row_id": rows.numpy(),
            "label": labels[rows].numpy(),
            "baseline": predictions[0][:, 0],
            "candidate": predictions[1][:, 0],
            "baseline_reachability": predictions[0][:, 1],
            "candidate_reachability": predictions[1][:, 1],
            "lemmatized": features[
                rows, COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start
            ].numpy(),
            "lexical_fields_enabled": features[
                rows, COST_FEATURE_SLICES[FeatureGroup.LEXICAL_FIELD_MASK]
            ]
            .sum(1)
            .numpy(),
            "pos_tags_enabled": features[
                rows, COST_FEATURE_SLICES[FeatureGroup.POS_MASK]
            ]
            .sum(1)
            .numpy(),
        }
    )
    if sidecar:
        columns = [
            sidecar["schema"].index(f"{side}_missing_identity")
            for side in ("source", "target")
        ]
        known = (sidecar["features"][rows][:, columns] == 0).all(1).numpy()
        frame = frame.with_columns(pl.Series("both_graph_identities_known", known))

    # Preserve exact row-level outputs and readable summaries for exploratory analysis.
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(settings.output_dir / "validation_predictions.parquet")
    long = (
        frame.unpivot(
            on=["baseline", "candidate"],
            index=[
                name for name in frame.columns if name not in {"baseline", "candidate"}
            ],
            variable_name="model",
            value_name="prediction",
        )
        .filter(pl.col("label") >= 0)
        .with_columns(
            (pl.col("prediction") - pl.col("label")).abs().alias("absolute_error")
        )
    )
    group_fields = ["label", "lemmatized", "lexical_fields_enabled", "pos_tags_enabled"]
    if sidecar:
        group_fields.append("both_graph_identities_known")
    for group in group_fields:
        summary = (
            long.group_by("model", group)
            .agg(
                pl.len().alias("rows"),
                pl.mean("absolute_error").alias("mae"),
                pl.mean("prediction").alias("mean_prediction"),
            )
            .sort("model", group)
        )
        summary.write_csv(settings.output_dir / f"by_{group}.csv")

    # Resample held-out groups together, respecting the run's evaluation question.
    split_by = identities[0].data.split_by
    grouping_columns = {
        "target": COST_FEATURE_SLICES[FeatureGroup.TARGET_EMBEDDING],
        "source": COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING],
        "configuration": slice(
            COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start, None
        ),
    }
    # Use the same row-equality grouping as data.loaders.split_indices.
    groups = (
        np.unique(
            features[rows, grouping_columns[split_by]].numpy(),
            axis=0,
            return_inverse=True,
        )[1]
        if split_by != "row"
        else rows.numpy()
    )
    reachable = frame["label"].to_numpy() >= 0
    errors = [
        np.abs(values[:, 0] - frame["label"].to_numpy()) for values in predictions
    ]
    difference = errors[1][reachable] - errors[0][reachable]
    interval = grouped_error_interval(difference, groups[reachable])
    report = {
        "baseline_mae": float(errors[0][reachable].mean()),
        "candidate_mae": float(errors[1][reachable].mean()),
        "candidate_minus_baseline_mae": float(difference.mean()),
        "held_out_group_bootstrap_95_interval": list(interval),
        "validation_groups_with_reachable_rows": len(np.unique(groups[reachable])),
        "bootstrap_grouping": split_by,
        "interpretation": (
            "Exploratory validation comparison. Selecting models on these rows makes the reported performance optimistic. "
            "This is not a route-search benchmark."
        ),
    }
    (settings.output_dir / "comparison.json").write_text(json.dumps(report, indent=2))

    # Show prediction compression and the cost groups hidden by ordinary MAE.
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    by_distance = pl.read_csv(settings.output_dir / "by_label.csv")
    for name in ("baseline", "candidate"):
        values = by_distance.filter(pl.col("model") == name)
        axes[0].plot(values["label"], values["mean_prediction"], marker="o", label=name)
        axes[1].plot(values["label"], values["mae"], marker="o", label=name)
    maximum = by_distance["label"].max()
    axes[0].plot([0, maximum], [0, maximum], color="gray", linestyle="--")
    for axis, title, ylabel in zip(
        axes,
        ("Mean prediction by true cost", "Error by true cost"),
        ("Predicted cost", "Mean absolute error"),
        strict=True,
    ):
        axis.set(xlabel="True directed cost", ylabel=ylabel, title=title)
        axis.legend()
    figure.savefig(settings.output_dir / "validation_costs.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    # This entry point exposes validation diagnostics only.
    compare_validation(CliApp.run(EvaluationSettings))
