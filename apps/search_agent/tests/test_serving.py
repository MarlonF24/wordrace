"""Check word-level prediction, semantic input validation and model-family settings."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
    GameMode,
    SelectableLexicalKey,
    WinkPosTag,
)
from search_agent.search.contracts import (
    CollideSearchPolicy,
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
    SearchPolicies,
    SearchPolicy,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.assembly import (
    PairFeatureAssembler,
    build_cost_features,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    EmptyGraphFeatures,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.language.lookup import (
    DatabaseEmbeddingLookup,
    WordEmbeddingLookup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.language.vectors import (
    cosine_similarity,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.pair_lookup import (
    PairFeatureLookup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.rules import (
    encode_rule_flags,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    InputSchema,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.heuristic import (
    PredictedCostHeuristic,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
    build_model,
    export_model,
    load_inference,
    load_model,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.classical import (
    ClassicalCostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    MODEL_SETTINGS,
    FeatureInputSettings,
    ResidualMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.serving.predictor import (
    LearnedCostPredictor,
)


def test_model_families_reject_irrelevant_and_inconsistent_options() -> None:
    """Each family accepts its own settings and checks the inputs its layers need."""
    # Options for attention cannot silently enter the residual MLP's configuration.
    with pytest.raises(ValidationError, match="Extra inputs"):
        MODEL_SETTINGS.validate_python({"architecture": "residual_mlp", "heads": 4})
    with pytest.raises(ValidationError, match="require language"):
        MODEL_SETTINGS.validate_python(
            {"architecture": "endpoint_mlp", "features": {"language": False}}
        )
    with pytest.raises(ValidationError, match="divisible"):
        MODEL_SETTINGS.validate_python(
            {"architecture": "endpoint_attention", "endpoint": {"width": 10}}
        )

    # Dense regression has no categorical head, so the declared field accepts None exclusively.
    with pytest.raises(ValidationError, match="cost_categories"):
        MODEL_SETTINGS.validate_python(
            {"architecture": "dense_mlp", "cost_categories": 17}
        )

    # Lane selection belongs to Collide, and language inclusion has two explicit states.
    with pytest.raises(ValidationError):
        SearchPolicy.model_validate({"alternate_lanes": True})
    assert CollideSearchPolicy.model_validate({"alternate_lanes": True}).alternate_lanes
    with pytest.raises(ValidationError):
        MODEL_SETTINGS.validate_python(
            {"architecture": "dense_mlp", "features": {"language": "all"}}
        )


def test_saved_search_settings_use_the_same_modes_as_the_game() -> None:
    """Reject obsolete keys before a model can silently use default settings."""
    # Each mode has a distinct setting so switching the policies fails the test.
    policies = SearchPolicies.model_validate(
        {
            "regular": {"heuristic_weight": 8},
            "collide": {"ordering": "uniform_cost"},
        }
    )
    assert policies.for_mode(GameMode.REGULAR).heuristic_weight == 8
    assert policies.for_mode(GameMode.COLLIDE).ordering == "uniform_cost"
    assert set(policies.model_dump()) == set(GameMode)

    with pytest.raises(ValidationError, match="normal"):
        SearchPolicies.model_validate({"normal": {"heuristic_weight": 8}})


def test_predictor_uses_injected_providers_and_fetches_target_once() -> None:
    """Compose a model with supplied providers and preserve word identity across batching."""
    # Inject a provider independently of its storage implementation.
    embeddings = AsyncMock(spec=WordEmbeddingLookup)
    embeddings.width = EMBEDDING_DIMENSION
    embeddings.fetch.side_effect = [
        np.ones((1, EMBEDDING_DIMENSION), dtype=np.float32),
        np.stack(
            (
                np.ones(EMBEDDING_DIMENSION, dtype=np.float32),
                np.zeros(EMBEDDING_DIMENSION, dtype=np.float32),
            )
        ),
    ]
    features = PairFeatureLookup(
        {"source": 0, "target": 1},
        embeddings,
        EmptyGraphFeatures(),
        PairFeatureAssembler(True),
        torch.device("cpu"),
    )
    model = build_model(ResidualMLPSettings(width=16, blocks=1)).eval()
    predictor = LearnedCostPredictor(model, features)

    async def predict() -> None:
        """Reuse a bound target while checking empty and repeated source batches."""
        session = AsyncMock(spec=AsyncSession)
        bound = await predictor.bind_target(
            "target",
            session,
            LinkLookupConstraints.from_rules(EdgeConstraints(), EdgeDirection.OUTGOING),
        )
        result = await bound(["source", "unknown", "source"])
        assert set(result) == {"source", "unknown"}
        assert all(np.isfinite(value.cost) for value in result.values())
        assert await bound([]) == {}
        assert embeddings.fetch.await_count == 2
        assert embeddings.fetch.await_args_list[0].args[0] == ["target"]
        assert embeddings.fetch.await_args_list[1].args[0] == ("source", "unknown")

        # The final heuristic carries the caller's assertions; raw predictions carry no bound flag.
        for declared in (False, True):
            with patch.object(predictor, "bind_target", AsyncMock(return_value=bound)):
                heuristic = PredictedCostHeuristic(
                    predictor, session, is_admissible=declared, is_consistent=declared
                )
                prepared = await heuristic.bind_target(
                    "target",
                    LinkLookupConstraints.from_rules(
                        EdgeConstraints(), EdgeDirection.OUTGOING
                    ),
                )
                assert prepared.is_admissible is declared
                assert prepared.is_consistent is declared

    asyncio.run(predict())

    # Reject incompatible components at assembly time, before any provider can be called.
    graph_only = build_model(
        ResidualMLPSettings(
            features=FeatureInputSettings(language=False), width=16, blocks=1
        )
    )
    with pytest.raises(ValueError, match="Language inputs"):
        LearnedCostPredictor(graph_only, features)


def test_classical_artifact_exposes_the_same_numerical_interface(
    tmp_path: Path,
) -> None:
    """Restore a fitted estimator directly with its required input selection and device."""
    # Fit minimal library estimators so the check covers our actual saved artifact format.
    values = np.arange(6, dtype=np.float32).reshape(-1, 1)
    bundle = ClassicalCostModel(
        cost_regressor=Ridge().fit(values, values[:, 0]),
        reachability=HistGradientBoostingClassifier(max_iter=1, min_samples_leaf=1).fit(
            values, values[:, 0] > 2
        ),
        columns=np.array([COST_FEATURE_COUNT]),
        structural_width=1,
        input_schema=InputSchema(graph_columns=("source_allowed_log_out_degree",)),
    )
    path = tmp_path / "model.joblib"
    bundle.save(path)

    # Loading must return the estimator itself, with no separate metadata container.
    restored = load_inference(
        path, torch.device("cpu"), expected_graph_columns=bundle.graph_columns
    )
    assert isinstance(restored, ClassicalCostModel)
    assert restored.features == FeatureInputSettings(
        language=False, graph_feature_count=1
    )
    assert restored.device == torch.device("cpu")
    assert restored.parameter_count is None
    features = torch.zeros((6, COST_FEATURE_COUNT + 1))
    features[:, -1] = torch.from_numpy(values[:, 0])
    torch.testing.assert_close(restored(features).cost, bundle(features).cost)


def test_feature_assembly_matches_training_inputs_and_saved_weights(
    tmp_path: Path,
) -> None:
    """Serving computes the training layout and reads existing family metadata."""
    # The embedding heuristic treats zero vectors as unrelated and preserves direction.
    np.testing.assert_allclose(
        cosine_similarity(
            np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]), np.array([1.0, 0.0])
        ),
        [0, 1, -1],
    )

    # Compare independent NumPy preparation and exportable Torch preparation,
    # including zero vectors for which cosine division needs explicit protection.
    rng = np.random.default_rng(42)
    source = rng.normal(size=(3, EMBEDDING_DIMENSION)).astype(np.float32)
    source[0] = 0
    target = source[::-1].copy()
    fields = (np.arange(NUM_SELECTABLE_LEXICAL_KEYS) % 2).astype(np.float32)
    pos = (np.arange(NUM_WINK_POS_TAGS) % 3 == 0).astype(np.float32)
    rules = torch.from_numpy(
        np.concatenate(([1], fields, pos, [1, 0, 0])).astype(np.float32)
    ).expand(3, -1)
    # Serving encodes the same selected rules as independently prepared training inputs.
    constraints = LinkLookupConstraints(
        edge_direction=EdgeDirection.OUTGOING,
        lemmatized=True,
        available_lexical_fields=frozenset(
            field for index, field in enumerate(SelectableLexicalKey) if fields[index]
        ),
        available_pos=frozenset(
            tag for index, tag in enumerate(WinkPosTag) if pos[index]
        ),
    )
    np.testing.assert_array_equal(encode_rule_flags(constraints), rules[0].numpy())
    expected = build_cost_features(source, target, constraints)
    actual = PairFeatureAssembler(True)(
        torch.from_numpy(source), torch.from_numpy(target), rules, torch.empty(3, 0)
    )
    torch.testing.assert_close(actual, expected)

    # Current bundles preserve the exact input meaning and trained weights.
    model = build_model(
        ResidualMLPSettings(
            width=16, blocks=1, features=FeatureInputSettings(language=False)
        )
    ).eval()
    path = tmp_path / "model.pt"
    export_model(model, path)
    restored = load_model(path, torch.device("cpu"))
    torch.testing.assert_close(
        restored(expected).cost, model(expected).cost, rtol=0, atol=0
    )

    # Old layouts must fail explicitly rather than silently shifting numerical columns.
    torch.save({"format_version": 2}, path)
    with pytest.raises(ValueError, match="format_version"):
        load_model(path, torch.device("cpu"))

    # Align database rows by word and replace absent or nonfinite vectors with zeros.
    async def read_vectors() -> None:
        """Exercise the language provider's alignment contract without a database."""
        rows = [
            ("last", np.ones(EMBEDDING_DIMENSION)),
            ("first", np.full(EMBEDDING_DIMENSION, np.nan)),
        ]
        with patch(
            "search_agent.search.generalised_search.scoring.heuristic.learned.features.language.lookup.get_semantic_embeddings",
            new_callable=AsyncMock,
            return_value=rows,
        ):
            values = await DatabaseEmbeddingLookup(True).fetch(
                ["first", "missing", "last"], AsyncMock(spec=AsyncSession)
            )
        np.testing.assert_array_equal(values[:2], 0)
        np.testing.assert_array_equal(values[2], 1)

    asyncio.run(read_vectors())
