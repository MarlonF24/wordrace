"""Protect label identities, graph bounds and auxiliary supervision in profile experiments."""

from __future__ import annotations

from pathlib import Path

import igraph as ig
import numpy as np
import pytest
import torch

from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.loaders import (
    CostDataModule,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples import (
    collect_scored_words,
    sample_goal_rows,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.storage import (
    MapCostDataset,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.index import (
    LANDMARK_PAIR_WIDTH,
    LOCAL_PAIR_WIDTH,
    GraphFeatureIndex,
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
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    TrainingDataSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.objectives import (
    CostObjective,
    ObjectiveSettings,
    legal_move_ranking_loss,
)


def test_directed_landmark_features_and_bounds_survive_storage(
    tmp_path: Path,
) -> None:
    """Stored features retain their order and encode a valid directed distance bound."""
    graph = ig.Graph(n=6, edges=[(0, 1), (1, 2), (2, 0), (3, 0), (2, 4)], directed=True)
    index = GraphFeatureIndex.build(graph, 3, 42)
    path = tmp_path / "index.npz"
    index.save(path)
    restored = GraphFeatureIndex.load(path)
    # Prefix descriptions must match the stored layout without parsing column names.
    assert restored.schema(2) == index.schema(2)
    assert len(index.schema(2)) == LOCAL_PAIR_WIDTH + 1 + 2 * LANDMARK_PAIR_WIDTH
    exact = np.asarray(graph.distances())
    for target in range(6):
        sources = np.arange(6)
        pairs = np.column_stack((sources, np.full(6, target)))
        bounds = np.expm1(restored.pairs(pairs)[:, -1])
        assert np.all(bounds <= exact[:, target] + 1e-6)
        assert np.allclose(
            index.pairs(np.column_stack((sources, np.full(6, target))), 2),
            restored.pairs(np.column_stack((sources, np.full(6, target))), 2),
        )


def test_teacher_sampling_is_independent_of_batch_iteration_order() -> None:
    """A restarted worker may receive the same candidate set in another order."""
    first: list[int] = []
    second: list[int] = []
    candidates = np.arange(500)
    collect_scored_words(first, np.random.default_rng(42), candidates)
    collect_scored_words(second, np.random.default_rng(42), candidates[::-1])
    assert first == second and len(first) == 256


def test_reverse_search_labels_and_recorded_comparisons_are_actual_moves() -> None:
    """Every generated label matches the profile; ranking partners really share an edge."""
    graph = ig.Graph(
        n=12,
        edges=[(i, (i + step) % 10) for i in range(10) for step in (1, 3)],
        directed=True,
    )
    sources, labels, cohorts, partners, parents = sample_goal_rows(
        graph, goal=3, count=32, rng=np.random.default_rng(42)
    )
    exact = np.asarray(graph.distances(source=[3], mode="in")[0])[sources]
    assert np.array_equal(labels, np.where(np.isfinite(exact), exact, -1))
    assert (sources[cohorts == 0] != 3).all() and (cohorts == 0).sum() == 16
    for row, partner in enumerate(partners):
        if row != partner:
            assert parents[row] == parents[partner]
            assert graph.are_adjacent(int(parents[row]), int(sources[row]))
            assert graph.are_adjacent(int(parents[row]), int(sources[partner]))


def test_explicit_id_splits_keep_ranking_partners_out_of_held_out_rows(
    tmp_path: Path,
) -> None:
    """Identical vectors do not collapse word IDs, and source splits cannot leak partners."""
    features, labels = torch.zeros(60, COST_FEATURE_COUNT), torch.ones(60)
    dataset, examples = tmp_path / "dataset.pt", tmp_path / "examples.pt"
    features[:, COST_FEATURE_SLICES[FeatureGroup.TRAVERSAL_DIRECTION].start] = 1
    MapCostDataset(features, labels).save(dataset)
    metadata = {
        "dataset_sha256": sha256_file(dataset),
        "node_pairs": torch.column_stack(
            (torch.arange(60), torch.arange(20).repeat_interleave(3))
        ),
        "ranking_partner": torch.arange(60).reshape(-1, 3).roll(1, dims=1).flatten(),
        "ranking_parent": torch.arange(20).repeat_interleave(3),
    }
    torch.save(metadata, examples)
    data = CostDataModule(
        TrainingDataSettings(path=dataset, examples_path=examples, split_by="source"),
        ranking=True,
    )
    data.setup()
    assert data.indices is not None and data.ranking_partners is not None
    training = set(data.indices[0].tolist())
    assert all(int(data.ranking_partners[row]) in training for row in training)
    assert len(next(iter(data.train_dataloader()))) == 4
    assert len(next(iter(data.val_dataloader()))) == 2
    # Sampling ablations keep assessment rows unchanged and cap fitting volume deterministically.
    metadata["kinds"] = torch.arange(60) % 2
    torch.save(metadata, examples)
    filtered = CostDataModule(
        data.settings.model_copy(
            update={"training_cohorts": (0,), "max_training_rows": 5}
        )
    )
    filtered.setup()
    assert filtered.indices is not None and len(filtered.indices[0]) == 5
    torch.testing.assert_close(filtered.indices[1], data.indices[1])
    torch.testing.assert_close(filtered.indices[2], data.indices[2])
    metadata["dataset_sha256"] = "other"
    torch.save(metadata, examples)
    with pytest.raises(ValueError, match="different dataset"):
        CostDataModule(data.settings).setup()


def test_endpoint_attention_categories_export_and_train_as_a_distribution(
    tmp_path: Path,
) -> None:
    """Endpoint graph tokens and directional projections retain categorical predictions."""
    model = build_model(
        MODEL_SETTINGS.validate_python(
            {
                "architecture": "endpoint_attention",
                "cost_categories": 17,
                "features": {"graph_feature_count": 78},
                "endpoint": {"include_graph": True, "shared_weights": False},
            }
        )
    ).eval()
    features = torch.randn(4, COST_FEATURE_COUNT + 78)
    prediction = model(features)
    from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
        CategoricalCostPredictionBatch,
    )

    assert isinstance(prediction, CategoricalCostPredictionBatch)
    torch.testing.assert_close(
        prediction.cost,
        (prediction.cost_logits.softmax(-1) * torch.arange(17)).sum(-1),
    )
    objective = CostObjective(
        ObjectiveSettings(cost_classification_weight=1), torch.ones(17)
    )
    loss = objective(prediction, torch.tensor([2.0, 4.0, 25.0, -1.0]))
    assert torch.isfinite(loss)
    loss.backward()
    path = tmp_path / "model.pt"
    export_model(model, path, graph_columns=tuple(f"graph_{i}" for i in range(78)))
    restored = load_model(path, torch.device("cpu"))
    torch.testing.assert_close(prediction.cost, restored(features).cost)


def test_ranking_ignores_ties_and_unreachable_labels() -> None:
    """Only a reversed preference between finite unequal distances needs correction."""
    labels, partner_labels = (
        torch.tensor([3.0, 2.0, -1.0]),
        torch.tensor([2.0, 2.0, 1.0]),
    )
    correct = legal_move_ranking_loss(
        torch.tensor([3.0, 100.0, 100.0]),
        labels,
        torch.tensor([2.0, 0.0, 0.0]),
        partner_labels,
        1,
    )
    reversed_order = legal_move_ranking_loss(
        torch.tensor([1.0, 100.0, 100.0]),
        labels,
        torch.tensor([2.0, 0.0, 0.0]),
        partner_labels,
        1,
    )
    assert correct == 0 and reversed_order == 2
