"""Identify saved inputs by content and encode report values as JSON.

These utilities are independent of model, data-loader and training libraries."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from hashlib import file_digest
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Identify the complete contents of path without loading it into one bytes object.

    Args:
        path: Readable artifact file, such as a tensor dataset or graph-feature file.

    Returns:
        Hexadecimal SHA-256 digest used for content comparisons after files are moved.
    """
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def metrics_json(results: list[Mapping[str, float]]) -> str:
    """Encode named results while representing undefined numeric metrics as JSON null.

    Args:
        results: Lightning-style list of metric-name to float mappings. NaN and
            infinity become null. Finite values retain their numeric values.

    Returns:
        Indented JSON string suitable for saving in validation/test report files.
    """
    report = [
        {
            name: value if math.isfinite(value) else None
            for name, value in metrics.items()
        }
        for metrics in results
    ]
    return json.dumps(report, indent=2, allow_nan=False)


def freeze_json(path: Path, value: str) -> None:
    """Write a decision once, rejecting a different recipe on subsequent attempts."""
    if path.exists() and json.loads(path.read_text()) != json.loads(value):
        raise ValueError(f"Refusing to change the frozen experiment record: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)
