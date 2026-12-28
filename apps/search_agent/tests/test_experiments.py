"""Verify experiment boundaries, objective weighting, and portable model artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.loaders import (
    CostDataModule,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.storage import (
    MapCostDataset,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
    build_model,
    export_model,
    load_model,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    MODEL_SETTINGS,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    CostPredictionBatch,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    TrainingDataSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.objectives import (
    CostGroupMAE,
    CostObjective,
    ObjectiveSettings,
    calculate_cost_group_weights,
)


@pytest.mark.parametrize(
    ("architecture", "graph_width"),
    [
        ("dense_mlp", 3),
        ("residual_mlp", 3),
        ("endpoint_mlp", 3),
        ("endpoint_attention", 3),
        ("iqe", 0),
    ],
)
def test_model_export_preserves_predictions_and_isolates_examples(
    tmp_path: Path, architecture: str, graph_width: int
) -> None:
    """All models preserve predictions across export and batch reordering."""
    model = build_model(
        MODEL_SETTINGS.validate_python(
            {
                "architecture": architecture,
                "features": {"graph_feature_count": graph_width},
            }
        )
    ).eval()
    features = torch.randn(4, COST_FEATURE_COUNT + graph_width)
    with torch.inference_mode():
        expected = model(features)
        reordered = model(features.flip(0))
    torch.testing.assert_close(expected.cost, reordered.cost.flip(0))
    artifact = tmp_path / "model.pt"
    export_model(
        model, artifact, graph_columns=tuple(f"feature_{i}" for i in range(graph_width))
    )
    restored = load_model(artifact, torch.device("cpu"))
    with torch.inference_mode():
        actual = restored(features)
    torch.testing.assert_close(expected.cost, actual.cost)
    torch.testing.assert_close(expected.reachable_logit, actual.reachable_logit)


def test_removed_language_features_cannot_affect_predictions() -> None:
    """Disabling language excludes all embedding columns from the network inputs."""
    model = build_model(
        MODEL_SETTINGS.validate_python(
            {"architecture": "dense_mlp", "features": {"language": False}}
        )
    ).eval()
    features = torch.randn(3, COST_FEATURE_COUNT)
    changed = features.clone()
    changed[:, : COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start] = 100
    with torch.inference_mode():
        torch.testing.assert_close(model(features).cost, model(changed).cost)


def test_cost_group_weights_and_macro_metric_exclude_unreachable_labels() -> None:
    """Rare costs receive bounded weights; macro MAE weights bins equally."""
    labels = torch.tensor([2.0, 4.0, 4.0, 4.0, 4.0, -1.0])
    settings = ObjectiveSettings(balance_costs=True)
    weights = calculate_cost_group_weights(labels, settings)
    assert weights[2] == 2 and weights[4] == 1
    assert weights.max() <= settings.max_cost_weight
    macro = CostGroupMAE()
    macro.update(torch.tensor([4.0, 5.0, 5.0, 5.0, 5.0, 100.0]), labels)
    assert macro.compute() == 1.5
    objective = CostObjective(settings, weights)
    prediction = CostPredictionBatch(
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
    settings = TrainingDataSettings(path=dataset)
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


def test_iqe_graph_encoder_keeps_word_representations_independent_of_the_other_word() -> (
    None
):
    """Rule-conditioned graph encoding preserves the IQE contract across ordered pairs."""
    from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
        GraphFeatureSettings,
    )
    from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
        FeatureInputSettings,
        IQESettings,
    )

    # Construct consistent per-word inputs while varying values shared by each pair.
    graph = GraphFeatureSettings(landmarks=2)
    source_columns, target_columns = graph.endpoint_columns()
    model = build_model(
        IQESettings(
            features=FeatureInputSettings(
                language=False, graph_feature_count=graph.column_count
            ),
            graph_feature_setting=graph,
            width=16,
            latent_width=16,
            dimensions_per_component=8,
        )
    )
    pairs = [(0, 0), (0, 1), (1, 2), (0, 2)]
    words = torch.randn(3, len(source_columns))
    features = torch.randn(len(pairs), COST_FEATURE_COUNT + graph.column_count)
    features[
        :, COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start : COST_FEATURE_COUNT
    ] = 1
    for row, (source, target) in enumerate(pairs):
        features[row, [COST_FEATURE_COUNT + index for index in source_columns]] = words[
            source
        ]
        features[row, [COST_FEATURE_COUNT + index for index in target_columns]] = words[
            target
        ]
    result = model(features)
    assert result.cost[0].abs() < 1e-6
    assert result.cost[3] <= result.cost[1] + result.cost[2] + 1e-6

    # Pair-dependent background values must not change the distance between encoded words.
    changed = features.clone()
    endpoint_columns = set(source_columns + target_columns)
    shared_columns = [
        COST_FEATURE_COUNT + index
        for index in range(graph.column_count)
        if index not in endpoint_columns
    ]
    changed[:, shared_columns] += 100
    torch.testing.assert_close(result.cost, model(changed).cost)
    (result.cost.mean() + result.reachable_logit.mean()).backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
