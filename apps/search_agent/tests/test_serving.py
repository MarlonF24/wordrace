"""Check word-level prediction, semantic input validation and model-family settings."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import igraph as ig
import numpy as np
import polars as pl
import pytest
import torch
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
)
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.features.encoding import PairInputEncoder
from search_agent.search.deep_learn.features.graph import GraphFeatureIndex
from search_agent.search.deep_learn.features.language import build_cost_features
from search_agent.search.deep_learn.features.schema import InputSchema
from search_agent.search.deep_learn.models.bundles import (
    build_model,
    export_model,
    load_model,
)
from search_agent.search.deep_learn.models.config import (
    MODEL_SETTINGS,
    DenseMLPSettings,
)
from search_agent.search.deep_learn.models.dense import DenseDistanceModel
from search_agent.search.deep_learn.models.legacy import read_model_settings
from search_agent.search.deep_learn.serving.config import (
    GraphProfile,
    SavedFile,
    ServingManifest,
)
from search_agent.search.deep_learn.serving.predictor import SavedWordPredictor
from search_agent.search.deep_learn.serving.prepare import PreparationSettings, prepare
from search_agent.search.deep_learn.training.config import (
    DataSettings,
    ExperimentIdentity,
)
from search_agent.search.scoring import LearnedCostHeuristic, SearchNode


def test_model_families_reject_irrelevant_and_inconsistent_options() -> None:
    """Each family accepts its own settings and checks the inputs its layers need."""
    # Options for attention cannot silently enter the residual MLP's configuration.
    with pytest.raises(ValidationError, match="Extra inputs"):
        MODEL_SETTINGS.validate_python({"architecture": "residual_mlp", "heads": 4})
    with pytest.raises(ValidationError, match="require language"):
        MODEL_SETTINGS.validate_python(
            {"architecture": "endpoint_mlp", "features": {"language": "none"}}
        )
    with pytest.raises(ValidationError, match="divisible"):
        MODEL_SETTINGS.validate_python(
            {"architecture": "endpoint_attention", "endpoint": {"width": 10}}
        )


def test_tensor_encoder_matches_training_inputs_and_legacy_weights(
    tmp_path: Path,
) -> None:
    """Serving computes the training layout and reads existing family metadata."""
    # Compare independent NumPy preparation and exportable Torch preparation,
    # including zero vectors for which cosine division needs explicit protection.
    rng = np.random.default_rng(42)
    source = rng.normal(size=(3, EMBEDDING_DIMENSION)).astype(np.float32)
    source[0] = 0
    target = source[::-1].copy()
    fields = np.ones(NUM_SELECTABLE_LEXICAL_KEYS, dtype=np.float32)
    pos = np.ones(NUM_WINK_POS_TAGS, dtype=np.float32)
    rules = torch.from_numpy(
        np.concatenate(([1], fields, pos)).astype(np.float32)
    ).expand(3, -1)
    expected = build_cost_features(source, target, True, fields, pos)
    actual = PairInputEncoder(True)(
        torch.from_numpy(source), torch.from_numpy(target), rules, torch.empty(3, 0)
    )
    torch.testing.assert_close(actual, expected)

    # Version-1 metadata reconstructs the same network and preserves its tensors.
    settings = read_model_settings(
        {"architecture": "residual", "width": 16, "blocks": 1, "drop_language": True},
    )
    model = build_model(settings).eval()
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "format_version": 1,
            "model_settings": {
                "architecture": "residual",
                "width": 16,
                "blocks": 1,
                "drop_language": True,
            },
            "state_dict": model.state_dict(),
        },
        path,
    )
    restored = load_model(path, torch.device("cpu"))
    torch.testing.assert_close(
        restored(expected).cost, model(expected).cost, rtol=0, atol=0
    )

    # The original production artifact contains plain dense tensors without metadata.
    dense = DenseDistanceModel(DenseMLPSettings()).eval()
    plain = tmp_path / "plain.pt"
    torch.save(dense.baseline.state_dict(), plain)
    restored_dense = load_model(plain, torch.device("cpu"))
    torch.testing.assert_close(
        restored_dense(expected).cost, dense(expected).cost, rtol=0, atol=0
    )


def test_graph_only_serving_skips_embeddings_and_rejects_wrong_inputs(
    tmp_path: Path,
) -> None:
    """Words map to the training graph inputs, and equal-width schema swaps fail."""
    # Save a complete small serving fixture with stable graph vertex identities.
    graph = ig.Graph(n=3, edges=[(0, 1), (1, 2), (2, 0)], directed=True)
    index = GraphFeatureIndex.build(graph, 1, 42)
    index.save(tmp_path / "index.npz")
    pl.DataFrame(
        {"word": ["apple", "banana", "cherry"], "node_id": [0, 1, 2]}
    ).write_parquet(tmp_path / "nodes.parquet")
    columns = tuple(index.schema())
    settings = MODEL_SETTINGS.validate_python(
        {
            "architecture": "residual_mlp",
            "width": 16,
            "blocks": 1,
            "features": {"language": "none", "graph_feature_count": len(columns)},
        }
    )
    model = build_model(settings).eval()
    export_model(model, tmp_path / "model.pt", graph_columns=columns)
    constraints = EdgeConstraints()
    manifest = ServingManifest(
        model=SavedFile(
            path=Path("model.pt"), sha256=sha256_file(tmp_path / "model.pt")
        ),
        inputs=InputSchema(graph_columns=columns),
        nodes=SavedFile(
            path=Path("nodes.parquet"), sha256=sha256_file(tmp_path / "nodes.parquet")
        ),
        profiles=(
            GraphProfile(
                constraints=constraints,
                index=SavedFile(
                    path=Path("index.npz"), sha256=sha256_file(tmp_path / "index.npz")
                ),
            ),
        ),
    )
    # Package the fixture through the real preparation path, including an old
    # run's identity and the exact graph rows its model was trained to consume.
    profile_dir = tmp_path / "normal-all-lemma"
    profile_dir.mkdir()
    index.save(profile_dir / "index.npz")
    pairs = torch.tensor([[0, 1], [1, 1], [2, 1]])
    dataset_hash = "fixture-dataset"
    torch.save(
        {
            "dataset_sha256": dataset_hash,
            "node_pairs": pairs,
            "profiles": ["normal-all-lemma"],
            "profile_ids": torch.zeros(3, dtype=torch.int64),
        },
        tmp_path / "examples.pt",
    )
    torch.save(
        {
            "dataset_sha256": dataset_hash,
            "schema": list(columns),
            "features": torch.from_numpy(index.pairs(pairs.numpy())),
        },
        tmp_path / "structure.pt",
    )
    (tmp_path / "inputs.json").write_text(
        '{"nodes_sha256": "'
        + sha256_file(tmp_path / "nodes.parquet")
        + '", "edges_sha256": "fixture-graph"}'
    )
    identity = ExperimentIdentity(
        dataset_sha256=dataset_hash,
        data=DataSettings(
            graph_revision="fixture-graph", structural_path=tmp_path / "structure.pt"
        ),
        structural_sha256=sha256_file(tmp_path / "structure.pt"),
        structural_schema=columns,
        examples_sha256=sha256_file(tmp_path / "examples.pt"),
    )
    (tmp_path / "identity.json").write_text(identity.model_dump_json())
    (tmp_path / "candidate_model.pt").write_bytes((tmp_path / "model.pt").read_bytes())
    path = prepare(
        PreparationSettings(
            run_dir=tmp_path,
            dataset_dir=tmp_path,
            nodes=tmp_path / "nodes.parquet",
            output_dir=tmp_path / "release",
        )
    )
    predictor = SavedWordPredictor.load(path, torch.device("cpu"))

    # An embedding query would fail this test. Unknown graph words use the saved
    # feature format's missing-identity flag rather than an unrelated embedding.
    async def predict() -> None:
        """Exercise the bound predictor using a mock session with no database access."""
        session = AsyncMock(spec=AsyncSession)
        with patch(
            "search_agent.search.deep_learn.serving.predictor.get_semantic_embeddings",
            new_callable=AsyncMock,
        ) as fetch:
            bound = await predictor.bind_target("banana", session, constraints)
            result = await bound(["apple", "missing"])
            assert set(result) == {"apple", "missing"}
            assert all(
                0 <= value.reachable_probability <= 1 for value in result.values()
            )
            # The serving facade supplies exactly the stored graph measurements.
            rule_values = torch.ones(
                2, 1 + NUM_SELECTABLE_LEXICAL_KEYS + NUM_WINK_POS_TAGS
            )
            features = PairInputEncoder(False)(
                torch.empty(2, 0),
                torch.empty(2, 0),
                rule_values,
                torch.from_numpy(index.pairs(np.array([[0, 1], [-1, 1]]))),
            )
            torch.testing.assert_close(
                torch.tensor([result[word].distance for word in ("apple", "missing")]),
                model(features).cost,
            )

            # Search consumes word predictions and always assigns zero to its target.
            heuristic = LearnedCostHeuristic(predictor=predictor, unreachable_penalty=2)
            target_node, source_node = (
                SearchNode("banana", 0, 0),
                SearchNode("apple", 1, 1),
            )
            score = await heuristic.bind_target(target_node, session, constraints)
            scores = await score([target_node, source_node])
            assert scores[target_node] == 0
            assert scores[source_node] == pytest.approx(
                max(0, result["apple"].distance)
                + 2 * (1 - result["apple"].reachable_probability)
            )
            fetch.assert_not_awaited()
        with pytest.raises(ValueError, match="requested game rules"):
            await predictor.bind_target(
                "banana", session, EdgeConstraints(lemmatized=False)
            )

    asyncio.run(predict())

    # Swapping names preserves tensor width but changes meaning, so loading fails.
    invalid = manifest.model_copy(
        update={"inputs": InputSchema(graph_columns=columns[::-1])}
    )
    # Use the original local files for the intentionally incorrect manifest.
    path = tmp_path / "invalid.json"
    path.write_text(invalid.model_dump_json())
    with pytest.raises(ValueError, match="different graph columns"):
        SavedWordPredictor.load(path, torch.device("cpu"))
