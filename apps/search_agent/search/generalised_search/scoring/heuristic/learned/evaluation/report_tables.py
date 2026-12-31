"""Prepare the measured values shared by route reports and format summary tables for Markdown."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from search_agent.db import GameMode

if TYPE_CHECKING:
    from search_agent.search.benchmark import BenchmarkQueryMeasurement


def read_route_queries(path: Path) -> pl.DataFrame:
    """Load measurements before resuming a run or repeating its searches.

    Args:
        path: Parquet file for one rule case or a complete route report.

    Returns:
        All rows, including failed searches and both game modes.

    Raises:
        ValueError: A row has a missing or unknown game mode. Filtering such a
            report by mode could silently drop part of the comparison.
    """
    # Check each distinct label once, even when many models ran the same query.
    queries = pl.read_parquet(path)
    for mode in queries["mode"].unique():
        if mode not in GameMode:
            raise ValueError(
                f"Unknown game mode {mode!r} in {path}. Regenerate the report in a new directory."
            )
    return queries


def route_measurements(measurement: BenchmarkQueryMeasurement) -> dict[str, object]:
    """Write the same result columns for learned and uniform cost searches.

    Args:
        measurement: Outcome of one search, including errors and work limits.

    Returns:
        Fields for a queries.parquet row. The caller adds the model name,
        word pair and game rules. Times are in seconds. In these reports a
        click costs one unit, so extra_cost is the number of extra moves.
    """
    return {
        "first_solution_seconds": measurement.first_solution_seconds,
        "scored_words": measurement.scored_words,
        "success": measurement.success,
        "length": measurement.length,
        "expansions": measurement.expansions,
        "seconds": measurement.elapsed_seconds,
        "feature_seconds": measurement.feature_seconds,
        "inference_seconds": measurement.inference_seconds,
        "error": measurement.error,
        "status": measurement.status,
        "extra_moves": measurement.extra_cost,
        "max_expansions": measurement.max_expansions,
        "timeout_seconds": measurement.timeout_seconds,
    }


def markdown_table(frame: pl.DataFrame) -> str:
    """Format a small numeric summary for a Markdown report.

    Args:
        frame: Rows to print in order. Column names and values should not contain
            the Markdown table separator.

    Returns:
        A header and one line per row, with floats rounded to four decimal places.
    """
    values = [
        [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        for row in frame.iter_rows()
    ]
    return "\n".join(
        [
            "| " + " | ".join(frame.columns) + " |",
            "| " + " | ".join("---" for _ in frame.columns) + " |",
            *["| " + " | ".join(row) + " |" for row in values],
        ]
    )
