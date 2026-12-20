"""Describe the meaning and order of columns saved with neural model weights."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from search_agent.search.deep_learn.features.language import COST_FEATURE_LAYOUT


class InputSchema(BaseModel):
    """Record the numerical inputs supplied to a trained model.

    Attributes:
        base_groups: Ordered pairs of feature-group name and number of columns.
            For example, the first pair describes the current word's language vector.
        graph_columns: Names of the appended graph measurements in column order.
            Reference-word identities are recorded by the serving manifest's index files.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    base_groups: tuple[tuple[str, int], ...] = COST_FEATURE_LAYOUT
    graph_columns: tuple[str, ...] = ()

    def require_layout(self, graph_feature_count: int) -> None:
        """Reject a different base layout or an incorrect number of graph columns."""
        # Equal widths alone cannot detect swapped features or changed feature meaning.
        if self.base_groups != COST_FEATURE_LAYOUT:
            raise ValueError(
                "The model's base feature groups differ from the input encoder."
            )
        if len(self.graph_columns) != graph_feature_count:
            raise ValueError(
                "The graph-column names do not match the model's feature count."
            )
        if len(set(self.graph_columns)) != len(self.graph_columns):
            raise ValueError("Graph-column names must be distinct.")
