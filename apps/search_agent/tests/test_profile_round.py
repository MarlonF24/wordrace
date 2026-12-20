"""Protect label identities, graph bounds and auxiliary supervision in profile experiments."""

from __future__ import annotations

from pathlib import Path

import igraph as ig
import numpy as np
import polars as pl
import pytest
import torch

from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.data.loaders import CostDataModule
from search_agent.search.deep_learn.data.route_examples import sample_goal_rows
from search_agent.search.deep_learn.data.sampled_pairs import MapCostDataset
from search_agent.search.deep_learn.evaluation.assessment import zero_heuristic
from search_agent.search.deep_learn.evaluation.routes import (
    benchmark_routes,
    bounded_search,
)
from search_agent.search.deep_learn.features.graph import (
    LANDMARK_PAIR_WIDTH,
    LOCAL_PAIR_WIDTH,
    GraphFeatureIndex,
)
from search_agent.search.deep_learn.features.language import COST_FEATURE_COUNT
from search_agent.search.deep_learn.models.bundles import (
    build_model,
    export_model,
    load_model,
)
from search_agent.search.deep_learn.models.config import MODEL_SETTINGS
from search_agent.search.deep_learn.training.config import DataSettings
from search_agent.search.deep_learn.training.objectives import (
    DistanceObjective,
    ObjectiveSettings,
    legal_move_ranking_loss,
)


def test_directed_landmark_bounds_and_negative_proofs_survive_storage(
    tmp_path: Path,
) -> None:
    """Neither a bound nor a negative proof may exclude a real directed route."""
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
        bounds = restored.lower_bound(sources, target)
        proof = restored.proves_unreachable(sources, target)
        assert np.all(bounds <= exact[:, target])
        assert np.isinf(exact[proof, target]).all()
        assert np.allclose(
            index.pairs(np.column_stack((sources, np.full(6, target))), 2),
            restored.pairs(np.column_stack((sources, np.full(6, target))), 2),
        )


def test_reverse_search_labels_and_recorded_comparisons_are_actual_moves() -> None:
    """Every generated label matches the profile; ranking partners really share an edge."""
    graph = ig.Graph(
        n=12,
        edges=[(i, (i + step) % 10) for i in range(10) for step in (1, 3)],
        directed=True,
    )
    sources, labels, cohorts, partners, parents = sample_goal_rows(
        graph, 3, np.arange(12), np.ones(12, dtype=bool), 32, np.random.default_rng(42)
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
        DataSettings(path=dataset, examples_path=examples, split_by="source"),
        ranking=True,
    )
    data.setup()
    assert data.indices is not None and data.ranking_partners is not None
    training = set(data.indices[0].tolist())
    assert all(int(data.ranking_partners[row]) in training for row in training)
    assert len(next(iter(data.train_dataloader()))) == 4
    assert len(next(iter(data.val_dataloader()))) == 2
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
                "distance_categories": 17,
                "features": {"graph_feature_count": 78},
                "endpoint": {"include_graph": True, "shared_weights": False},
            }
        )
    ).eval()
    features = torch.randn(4, COST_FEATURE_COUNT + 78)
    prediction = model(features)
    assert prediction.distance_logits is not None
    torch.testing.assert_close(
        prediction.cost,
        (prediction.distance_logits.softmax(-1) * torch.arange(17)).sum(-1),
    )
    objective = DistanceObjective(
        ObjectiveSettings(distance_classification_weight=1), torch.ones(17)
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


def test_route_budgets_and_directed_alt_do_not_claim_false_unreachability() -> None:
    """Budget exhaustion differs from an empty frontier, and ALT returns valid shortest paths."""
    graph = ig.Graph(n=5, edges=[(0, 1), (1, 2), (2, 0), (2, 3)], directed=True)
    index = GraphFeatureIndex.build(graph, 2, 42)
    assert (
        bounded_search(graph, 0, 3, zero_heuristic, 1, 10).status == "expansion_limit"
    )
    assert bounded_search(graph, 4, 3, zero_heuristic, 10, 10).status == "exhausted"
    for source in range(5):
        result = bounded_search(
            graph, source, 3, index.lower_bound, 10, 10, certificate=index
        )
        exact = graph.distances(source=[source], target=[3])[0][0]
        assert bool(result.path) == np.isfinite(exact)
        if result.path:
            assert len(result.path) - 1 == exact


def test_route_checkpoint_accepts_success_after_many_unreachable_queries(
    tmp_path: Path,
) -> None:
    """Successful lengths retain their integer type after more than 100 null rows."""
    graph = ig.Graph(n=5, edges=[(0, 1), (1, 2), (2, 0), (2, 3)], directed=True)
    index = GraphFeatureIndex.build(graph, 2, 42)
    output = tmp_path / "routes.parquet"
    # The first three cases exceed Polars' default inference window with null lengths.
    cases = [(4, 3, -1.0, 0)] * 3 + [(0, 3, 3.0, 0)]
    rows = benchmark_routes(
        graph,
        cases,
        {f"bfs-{i}": zero_heuristic for i in range(18)},
        (10, 20),
        10,
        "fixture",
        output,
        index,
    )
    restored = pl.read_parquet(output)
    assert rows.equals(restored)
    assert rows.schema["length"] == pl.Int64
    assert rows.schema["expansions"] == pl.Int64
    assert rows.filter(pl.col("status") == "success")["length"].to_list() == [3] * 37
