"""Format numerical experiment summaries for Markdown reports."""

from __future__ import annotations

import polars as pl


def markdown_table(frame: pl.DataFrame) -> str:
    """Format the supplied column names and rows as a Markdown table."""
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
