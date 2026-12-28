"""Regression tests for data partitioning, complete-set metrics, and artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from search_agent.search.generalised_search.scoring.heuristic.learned.data.loaders import (
    split_indices,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.storage import (
    MapCostDataset,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    GRAPH_SETTING_COLUMNS,
    TARGET_EMBEDDING_COLUMNS,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    DenseMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.dense import (
    DenseCostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    CostPredictionBatch,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    ExperimentIdentity,
    ExperimentSettings,
    TrainingDataSettings,
    TrainingSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.metrics import (
    CostMetrics,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.objectives import (
    COST_BIN_MAX,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.runner import (
    run,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.task import (
    CostTask,
)


def test_group_splits_are_disjoint_complete_and_reproducible() -> None:
    """Repeated targets/configurations stay together, independent of input order."""
    # Give every group repeated rows so row splitting would leak group identity.
    features = torch.zeros(60, COST_FEATURE_COUNT)
    groups = torch.arange(20).repeat_interleave(3).float()
    features[:, TARGET_EMBEDDING_COLUMNS] = groups[:, None]
    features[:, COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING]] = groups[:, None]
    features[:, GRAPH_SETTING_COLUMNS] = groups[:, None]
    for split_by, columns in (
        ("target", TARGET_EMBEDDING_COLUMNS),
        ("source", COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING]),
        ("configuration", GRAPH_SETTING_COLUMNS),
    ):
        settings = TrainingDataSettings.model_validate({"split_by": split_by})
        partitions = split_indices(features, settings, 42)
        repeat = split_indices(features, settings, 42)
        assert all(torch.equal(left, right) for left, right in zip(partitions, repeat))
        assert torch.equal(torch.cat(partitions).sort().values, torch.arange(60))
        identities = [
            set(features[indices, columns.start].tolist()) for indices in partitions
        ]
        assert all(
            identities[left].isdisjoint(identities[right])
            for left, right in ((0, 1), (0, 2), (1, 2))
        )


def test_invalid_split_settings_fail_before_training() -> None:
    """Reject exhausted training fractions and too few independent groups."""
    with pytest.raises(ValidationError):
        TrainingDataSettings(validation_fraction=0.5, test_fraction=0.5)
    with pytest.raises(ValueError, match="three distinct groups"):
        split_indices(torch.zeros(5, COST_FEATURE_COUNT), TrainingDataSettings(), 42)

    # Model/output mismatches fail while parsing settings, before the runner does any work.
    with pytest.raises(ValidationError, match="enabled together"):
        ExperimentSettings.model_validate(
            {"objective": {"cost_classification_weight": 1}}
        )


def test_metrics_use_all_rows_instead_of_averaging_batch_metrics() -> None:
    """Unequal batches and an unreachable-only batch match direct calculations."""
    # Positive labels have deliberately different means and unequal batch counts.
    labels = torch.tensor([1.0, 2.0, -1.0, 5.0, 8.0, -1.0, -1.0])
    costs = torch.tensor([2.0, 4.0, 99.0, 4.0, 10.0, 99.0, 99.0])
    logits = torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0])
    metrics = CostMetrics()
    for indices in (slice(0, 2), slice(2, 5), slice(5, 7)):
        metrics.update(
            CostPredictionBatch(costs[indices], logits[indices]), labels[indices]
        )
    result = metrics.compute()

    # Compare against full-partition statistics, not third-party batch behavior.
    reachable = labels >= 0
    residuals = costs[reachable] - labels[reachable]
    assert result["reachable_cost_mae"] == pytest.approx(residuals.abs().mean().item())
    assert result["reachable_cost_residual_std"] == pytest.approx(
        residuals.std(correction=0).item()
    )
    expected_r2 = (
        1
        - residuals.square().sum()
        / (labels[reachable] - labels[reachable].mean()).square().sum()
    )
    assert result["reachable_cost_r2"] == pytest.approx(expected_r2.item())
    assert result["reachability_precision"] == pytest.approx(3 / 4)
    assert result["reachability_recall"] == pytest.approx(3 / 4)
    assert result["reachability_specificity"] == pytest.approx(2 / 3)

    # A pass with no reachable rows reports undefined regression explicitly.
    metrics.reset()
    metrics.update(CostPredictionBatch(costs[-2:], logits[-2:]), labels[-2:])
    assert torch.isnan(metrics.compute()["reachable_cost_mae"])
    assert torch.isnan(metrics.compute()["reachable_cost_r2"])


def test_training_export_evaluation_and_epoch_boundary_resume(tmp_path: Path) -> None:
    """Exercise the complete owned workflow on synthetic data without a database."""
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(60, COST_FEATURE_COUNT, generator=generator)
    labels = (torch.arange(60) % 7).float()
    labels[::4] = -1
    dataset_path = tmp_path / "dataset.pt"
    MapCostDataset(features, labels).save(dataset_path)
    settings = ExperimentSettings(
        data=TrainingDataSettings(path=dataset_path, batch_size=20),
        training=TrainingSettings(epochs=1, accelerator="cpu"),
        test_after_fit=True,
        output_dir=tmp_path / "run",
    )
    results = run(settings)
    assert np.isfinite(results[0]["test/reachable_cost_mae"])
    assert (settings.output_dir / "split_indices.pt").is_file()
    assert (settings.output_dir / "identity.json").is_file()
    checkpoint = settings.output_dir / "checkpoints/last.ckpt"
    state = torch.load(checkpoint, weights_only=False)
    assert state["optimizer_states"] and state["lr_schedulers"]

    # Experiment bundles load without a Lightning wrapper.
    from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
        load_model,
    )

    exported = load_model(
        settings.output_dir / "candidate_model.pt", torch.device("cpu")
    )
    assert not exported.training
    assert exported(features[:2]).cost.shape == (2,)
    evaluated = run(
        settings.model_copy(
            update={
                "mode": "evaluate",
                "checkpoint": checkpoint,
                "data": settings.data.model_copy(update={"batch_size": 17}),
                "training": settings.training.model_copy(
                    update={"accelerator": "auto"}
                ),
            }
        )
    )
    assert np.isfinite(evaluated[0]["test/reachable_cost_mae"])
    resumed = run(settings.model_copy(update={"checkpoint": checkpoint}))
    assert np.isfinite(resumed[0]["test/reachable_cost_mae"])

    # Copied-run diagnostics use the saved validation indices and never test rows.
    import polars as pl

    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.prediction_evaluation import (
        PredictionEvaluationSettings,
        compare_validation,
    )

    analysis_dir = tmp_path / "analysis"
    compare_validation(
        PredictionEvaluationSettings(
            baseline_dir=settings.output_dir,
            candidate_dir=settings.output_dir,
            dataset=dataset_path,
            output_dir=analysis_dir,
        )
    )
    predictions = pl.read_parquet(analysis_dir / "validation_predictions.parquet")
    saved_indices = torch.load(
        settings.output_dir / "split_indices.pt", weights_only=True
    )
    assert predictions["row_id"].to_list() == saved_indices[1].tolist()
    assert predictions["baseline"].to_list() == predictions["candidate"].to_list()

    # Dataset identity is checked before accepting checkpoint state.
    task = CostTask(
        settings.training,
        ExperimentIdentity(dataset_sha256="different", data=settings.data),
        settings.model,
        settings.objective,
        torch.ones(COST_BIN_MAX + 1),
    )
    with pytest.raises(ValueError, match="differs"):
        task.on_load_checkpoint(state)


def test_ablation_counts_every_row_once_and_uses_shared_groups() -> None:
    """Unequal batches produce a complete summary with one value per group/head."""
    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.ablation import (
        feature_attributions,
    )
    from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
        COST_FEATURE_SLICES,
    )

    # Compare one group's summary to direct model output changes over every row.
    torch.manual_seed(9)
    model = DenseCostModel(DenseMLPSettings()).eval()
    features = torch.randn(5, COST_FEATURE_COUNT)
    batches = [(features[:2], torch.zeros(2)), (features[2:], torch.zeros(3))]
    result = feature_attributions(model, batches, torch.device("cpu"))
    assert result.height == 2 * len(COST_FEATURE_SLICES)
    assert set(result["rows"].to_list()) == {5}
    ablated = features.clone()
    ablated[:, COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING]] = 0
    with torch.inference_mode():
        expected = (model(features).cost - model(ablated).cost).abs()
    row = result.filter(
        (result["head"] == "cost") & (result["group"] == "current_embedding")
    ).row(0, named=True)
    assert row["mean_absolute_attribution"] == pytest.approx(
        expected.mean().item(), abs=1e-7
    )
    assert row["standard_deviation"] == pytest.approx(
        expected.std(correction=0).item(), abs=1e-7
    )


def test_error_interval_resamples_whole_groups_and_preserves_row_weights() -> None:
    """Unequal group sizes keep their row weights in a paired comparison."""
    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.prediction_evaluation import (
        grouped_error_interval,
    )

    # Enumerate the same seeded draws independently to detect accidental group averaging.
    differences = np.array([-3.0, -3.0, 1.0, 1.0, 1.0, 8.0])
    groups = np.array([10, 10, 20, 20, 20, 30])
    sampled = np.random.default_rng(42).integers(3, size=(2000, 3))
    expected = np.array([-6.0, 3.0, 8.0])[sampled].sum(axis=1) / np.array([2, 3, 1])[
        sampled
    ].sum(axis=1)
    np.testing.assert_allclose(
        grouped_error_interval(differences, groups),
        np.quantile(expected, [0.025, 0.975]),
    )

    # With one group, all resamples contain the same observations. Empty input has no estimate.
    assert grouped_error_interval(differences, np.zeros(6)) == (
        differences.mean(),
        differences.mean(),
    )
    with pytest.raises(ValueError, match="nonempty"):
        grouped_error_interval(np.array([]), np.array([]))
