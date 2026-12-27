"""Identify saved inputs by content and encode report values as JSON.

These utilities are independent of model, data-loader and training libraries."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import ConfigDict, TypeAdapter
from search_agent.search.graph.artifacts import sha256_file

__all__ = ["freeze_json", "metrics_json", "sha256_file"]

# Pydantic's JSON serializer represents undefined metrics using valid JSON nulls.
_METRICS_JSON = TypeAdapter(
    list[Mapping[str, float]], config=ConfigDict(ser_json_inf_nan="null")
)


def metrics_json(results: list[Mapping[str, float]]) -> str:
    """Encode named results while representing undefined numeric metrics as JSON null.

    Args:
        results: Lightning-style list of metric-name to float mappings. NaN and
            infinity become null. Finite values retain their numeric values.

    Returns:
        Indented JSON string suitable for saving in validation/test report files.
    """
    return _METRICS_JSON.dump_json(results, indent=2).decode()


def freeze_json(path: Path, value: str) -> None:
    """Write a decision once, rejecting a different recipe on subsequent attempts."""
    if path.exists() and json.loads(path.read_text()) != json.loads(value):
        raise ValueError(f"Refusing to change the frozen experiment record: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)
