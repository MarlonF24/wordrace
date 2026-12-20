"""Check word-level prediction, semantic input validation and model-family settings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
)
from search_agent.search.deep_learn.features.encoding import PairInputEncoder
from search_agent.search.deep_learn.features.language import build_cost_features
from search_agent.search.deep_learn.models.bundles import (
    build_model,
    load_model,
)
from search_agent.search.deep_learn.models.config import (
    MODEL_SETTINGS,
    DenseMLPSettings,
)
from search_agent.search.deep_learn.models.dense import DenseDistanceModel
from search_agent.search.deep_learn.models.legacy import read_model_settings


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
