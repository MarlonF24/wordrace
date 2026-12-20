"""Verify experiment boundaries, objective weighting, and portable model artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.data.loaders import CostDataModule
from search_agent.search.deep_learn.data.sampled_pairs import MapCostDataset
from search_agent.search.deep_learn.features.language import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.deep_learn.models.bundles import (
    build_model,
    export_model,
    load_model,
)
from search_agent.search.deep_learn.models.config import MODEL_SETTINGS
from search_agent.search.deep_learn.models.outputs import CostPrediction
from search_agent.search.deep_learn.training.config import (
    DataSettings,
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
