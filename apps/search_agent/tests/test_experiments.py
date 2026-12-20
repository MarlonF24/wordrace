"""Verify experiment boundaries, objective weighting, and portable model artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import igraph as ig
import numpy as np
import pytest
import torch
from pydantic import ValidationError

from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.data.loaders import CostDataModule
from search_agent.search.deep_learn.data.sampled_pairs import MapCostDataset
from search_agent.search.deep_learn.experiments.plans import PlanSettings, build_plan
from search_agent.search.deep_learn.experiments.queue import (
    ExperimentPlan,
    SuiteSettings,
    Trial,
    execute,
    summarize,
)
from search_agent.search.deep_learn.features.language import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.deep_learn.features.prepare import pair_structural_features
from search_agent.search.deep_learn.models.bundles import (
    build_model,
    export_model,
    load_model,
)
from search_agent.search.deep_learn.models.config import MODEL_SETTINGS
from search_agent.search.deep_learn.models.outputs import CostPrediction
from search_agent.search.deep_learn.training.config import (
    DataSettings,
    ExperimentSettings,
)
from search_agent.search.deep_learn.training.objectives import (
    DistanceMacroMAE,
    DistanceObjective,
    ObjectiveSettings,
    distance_weights,
)


@pytest.mark.parametrize(
    "architecture", ["dense_mlp", "residual_mlp", "endpoint_mlp", "endpoint_attention"]
)
def test_model_export_preserves_predictions_and_isolates_examples(
    tmp_path: Path, architecture: str
) -> None:
    """All models preserve predictions across export and batch reordering."""
    model = build_model(
        MODEL_SETTINGS.validate_python(
            {"architecture": architecture, "features": {"graph_feature_count": 3}}
        )
    ).eval()
    features = torch.randn(4, COST_FEATURE_COUNT + 3)
    with torch.inference_mode():
        expected = model(features)
        reordered = model(features.flip(0))
    torch.testing.assert_close(expected.cost, reordered.cost.flip(0))
    artifact = tmp_path / "model.pt"
    export_model(model, artifact, graph_columns=("first", "second", "third"))
    restored = load_model(artifact, torch.device("cpu"))
    with torch.inference_mode():
        actual = restored(features)
    torch.testing.assert_close(expected.cost, actual.cost)
    torch.testing.assert_close(expected.reachable_logit, actual.reachable_logit)


@pytest.mark.parametrize("drop_language", [False, True])
def test_removed_language_features_cannot_affect_predictions(
    drop_language: bool,
) -> None:
    """Feature removal excludes the selected columns from the actual network inputs."""
    model = build_model(
        MODEL_SETTINGS.validate_python(
            {
                "architecture": "dense_mlp",
                "features": {
                    "language": ("none" if drop_language else "without_product")
                },
            }
        )
    ).eval()
    features = torch.randn(3, COST_FEATURE_COUNT)
    changed = features.clone()
    columns = (
        slice(0, COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start)
        if drop_language
        else COST_FEATURE_SLICES[FeatureGroup.PRODUCT_VECTOR]
    )
    changed[:, columns] = 100
    with torch.inference_mode():
        torch.testing.assert_close(model(features).cost, model(changed).cost)


def test_distance_weights_and_macro_metric_exclude_unreachable_labels() -> None:
    """Rare distances receive bounded weights; macro MAE weights bins equally."""
    labels = torch.tensor([2.0, 4.0, 4.0, 4.0, 4.0, -1.0])
    settings = ObjectiveSettings(balance_distances=True)
    weights = distance_weights(labels, settings)
    assert weights[2] == 2 and weights[4] == 1
    assert weights.max() <= settings.max_distance_weight
    macro = DistanceMacroMAE()
    macro.update(torch.tensor([4.0, 5.0, 5.0, 5.0, 5.0, 100.0]), labels)
    assert macro.compute() == 1.5
    objective = DistanceObjective(settings, weights)
    prediction = CostPrediction(
        torch.ones(3, requires_grad=True), torch.zeros(3, requires_grad=True)
    )
    loss = objective(prediction, torch.full((3,), -1.0))
    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.cost.grad is not None and not prediction.cost.grad.any()


def test_screening_plan_rejects_test_peeking(tmp_path: Path) -> None:
    """A trial cannot silently evaluate its test partition during screening."""
    with pytest.raises(ValidationError, match="without test evaluation"):
        ExperimentPlan(
            description="invalid",
            output_dir=tmp_path,
            trials=(
                Trial(
                    name="bad",
                    hypothesis="invalid",
                    settings=ExperimentSettings(test_after_fit=True),
                ),
            ),
        )


def test_structural_features_keep_missing_flags_and_directed_landmark_bounds() -> None:
    """Missing identities are explicit; full-graph landmark bounds respect direction."""
    graph = ig.Graph(n=5, edges=[(0, 1), (1, 2), (2, 0), (3, 0), (2, 4)], directed=True)
    pairs = np.array([[0, 2], [3, 4], [-1, 0]])
    local, geometry, local_names, landmark_names, _ = pair_structural_features(
        graph, pairs, 2, 42
    )
    assert local.shape == (3, len(local_names))
    assert geometry.shape == (3, len(landmark_names))
    assert local[-1, local_names.index("source_missing_identity")] == 1
    assert local[-1, local_names.index("same_strong_component")] == 0
    assert np.isfinite(geometry).all()
    for row, (start, target) in enumerate(pairs[:2]):
        bound = np.expm1(geometry[row, -1])
        distance = graph.distances(source=[int(start)], target=[int(target)])[0][0]
        assert 0 <= bound <= distance + 1e-6


def test_structural_sidecar_preserves_rows_and_partitions(tmp_path: Path) -> None:
    """Appending features keeps the original target split and rejects other datasets."""
    features = torch.randn(60, COST_FEATURE_COUNT)
    labels = torch.ones(60)
    dataset = tmp_path / "data.pt"
    MapCostDataset(features, labels).save(dataset)
    settings = DataSettings(path=dataset)
    original = CostDataModule(settings)
    original.setup()
    sidecar = tmp_path / "structure.pt"
    extra = torch.arange(60).float().reshape(-1, 1)
    payload = {
        "dataset_sha256": sha256_file(dataset),
        "schema": ["row_number"],
        "features": extra,
    }
    torch.save(payload, sidecar)
    augmented = CostDataModule(settings.model_copy(update={"structural_path": sidecar}))
    augmented.setup()
    assert augmented.dataset is not None
    assert torch.equal(augmented.dataset.tensors[0][:, -1:], extra)
    assert original.indices is not None and augmented.indices is not None
    assert all(
        torch.equal(left, right)
        for left, right in zip(original.indices, augmented.indices)
    )
    torch.save(payload | {"dataset_sha256": "other"}, sidecar)
    with pytest.raises(ValueError, match="different dataset"):
        CostDataModule(augmented.settings).setup()


def test_suite_summarizes_validation_only_and_freezes_executed_plan(
    tmp_path: Path,
) -> None:
    """Skip completed jobs and reject changed plans without reading test scores."""
    plan = build_plan(
        PlanSettings(
            stage="language", dataset=tmp_path / "data.pt", output_dir=tmp_path
        )
    )
    plan = plan.model_copy(update={"trials": plan.trials[:2]})
    for index, trial in enumerate(plan.trials):
        trial.settings.output_dir.mkdir()
        (trial.settings.output_dir / "validation_metrics.json").write_text(
            json.dumps([{"val/reachable_cost_mae": 0.6 + index}])
        )
        (trial.settings.output_dir / "test_metrics.json").write_text(
            json.dumps([{"test/reachable_cost_mae": 100 - index}])
        )
    assert [row["trial"] for row in summarize(plan)] == [
        trial.name for trial in plan.trials
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(plan.model_dump_json())
    (tmp_path / "status.json").write_text(
        json.dumps({trial.name: {"exit_code": 0} for trial in plan.trials})
    )
    execute(SuiteSettings(manifest=manifest))
    changed = plan.model_copy(update={"description": "Changed plan"})
    manifest.write_text(changed.model_dump_json())
    with pytest.raises(ValueError, match="queued plan"):
        execute(SuiteSettings(manifest=manifest))
