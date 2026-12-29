"""Define the order and meaning of the numbers that describe one word pair.

Training and prediction must put each value in the same column. A model
can accept a row of the right length even when two columns have swapped
meanings, so we save the layout along with the inputs.
"""

from __future__ import annotations

from enum import StrEnum
from itertools import accumulate

import torch as t
from jaxtyping import Float
from pydantic import BaseModel, ConfigDict
from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
)
from search_agent.search.contracts import EdgeDirection


class FeatureGroup(StrEnum):
    """Name the regions of a numerical word-pair row.

    Values are stable names used in saved schemas and reports. Python code uses
    the enum members so misspelled feature names can be caught by the type checker.
    """

    CURRENT_EMBEDDING = "current_embedding"
    """Stored language vector of the source word."""
    TARGET_EMBEDDING = "target_embedding"
    """Stored language vector of the target word."""
    DIFFERENCE_VECTOR = "difference_vector"
    """Target vector minus source vector, value by value."""
    COSINE_SIMILARITY = "cosine_similarity"
    """Dot product divided by the product of vector lengths."""
    EUCLIDEAN_DISTANCE = "euclidean_distance"
    """Straight-line distance between the language vectors."""
    DOT_PRODUCT = "dot_product"
    """Sum of the elementwise products of the language vectors."""
    LEMMATIZED = "lemmatized"
    """1 when a click leads to the word's lemma ("eat" for "eats").
    0 when it leads to the displayed spelling ("eats")."""
    LEXICAL_FIELD_MASK = "lexical_field_mask"
    """Enabled dictionary fields in SelectableLexicalKey order."""
    POS_MASK = "pos_mask"
    """Allowed parts of speech in WinkPosTag order."""
    TRAVERSAL_DIRECTION = "traversal_direction"
    """One-hot traversal direction in EdgeDirection declaration order."""
    GRAPH_FEATURES = "graph_features"
    """Appended graph measurements, whose width and ordered names
    are supplied by InputSchema.graph_columns rather than the base layout."""


# Each group contributes these numbers of columns to one source/target feature row.
# Insertion order determines where those values occur in the row.
# For example, the source vector comes first, followed by the target vector.
# build_cost_features writes this order, and COST_FEATURE_SLICES locates each group
# when training, predicting, separating evaluation examples, or testing feature removal.
COST_FEATURE_WIDTHS: dict[FeatureGroup, int] = {
    FeatureGroup.CURRENT_EMBEDDING: EMBEDDING_DIMENSION,
    FeatureGroup.TARGET_EMBEDDING: EMBEDDING_DIMENSION,
    FeatureGroup.DIFFERENCE_VECTOR: EMBEDDING_DIMENSION,
    FeatureGroup.COSINE_SIMILARITY: 1,
    FeatureGroup.EUCLIDEAN_DISTANCE: 1,
    FeatureGroup.DOT_PRODUCT: 1,
    FeatureGroup.LEMMATIZED: 1,
    FeatureGroup.LEXICAL_FIELD_MASK: NUM_SELECTABLE_LEXICAL_KEYS,
    FeatureGroup.POS_MASK: NUM_WINK_POS_TAGS,
    FeatureGroup.TRAVERSAL_DIRECTION: len(EdgeDirection),
}
"""Number of columns contributed by each base feature group, in storage order."""
_feature_offsets = (0, *accumulate(COST_FEATURE_WIDTHS.values()))
COST_FEATURE_SLICES: dict[FeatureGroup, slice] = {
    name: slice(start, stop)
    for name, start, stop in zip(
        COST_FEATURE_WIDTHS, _feature_offsets[:-1], _feature_offsets[1:], strict=True
    )
}
"""Column slices locating each base feature group within a complete input row."""
COST_FEATURE_COUNT = sum(COST_FEATURE_WIDTHS.values())
"""Number of columns in the base feature row before optional graph measurements."""
# Serialize plain strings so tensor bundles remain readable with weights_only=True.
COST_FEATURE_LAYOUT = tuple(
    (group.value, width) for group, width in COST_FEATURE_WIDTHS.items()
)
"""Ordered feature-group names and widths saved with model inputs."""
TARGET_EMBEDDING_COLUMNS = COST_FEATURE_SLICES[FeatureGroup.TARGET_EMBEDDING]
"""Slice locating the target word's language vector in a base input row."""
GRAPH_SETTING_COLUMNS = slice(
    COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start, COST_FEATURE_COUNT
)
"""Slice containing the word-form, dictionary-field, POS, and traversal-direction flags."""
UNREACHABLE_COST_LABEL = -1.0
"""Negative label reserved for pairs with no legal path."""
# Shortest-path costs are non-negative, so negative labels are reserved for
# unreachable pairs and can be masked out of cost-regression terms.
REACHABLE_COST_LABEL_MIN = 0.0
"""Lowest numeric label for a reachable pair; zero means identical endpoints."""

# Shape strings describe tensor dimensions. A leading space keeps a single
# dimension name from being interpreted as a Python type by static tools.
type CostFeatureBatch = Float[t.Tensor, f"batch_size {COST_FEATURE_COUNT}"]
"""Floating-point tensor of base feature rows in COST_FEATURE_LAYOUT order."""
type CostLabelBatch = Float[t.Tensor, " batch_size"]
"""One scalar path-cost label per example, including the unreachable sentinel."""


class InputSchema(BaseModel):
    """Record the numerical inputs supplied to a trained model."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    base_groups: tuple[tuple[str, int], ...] = COST_FEATURE_LAYOUT
    """Ordered pairs of feature-group name and number of columns.
    For example, the first pair describes the current word's language vector."""
    graph_columns: tuple[str, ...] = ()
    """Names of the appended graph measurements in column order.
    Reference-word identities are recorded by the serving manifest's index files."""

    def require_layout(self, graph_feature_count: int) -> None:
        """Reject a different base layout or an incorrect number of graph columns."""
        # Equal widths alone cannot detect swapped features or changed feature meaning.
        if self.base_groups != COST_FEATURE_LAYOUT:
            raise ValueError(
                "The model's base feature groups differ from the feature assembler."
            )
        if len(self.graph_columns) != graph_feature_count:
            raise ValueError(
                "The graph-column names do not match the model's feature count."
            )
        if len(set(self.graph_columns)) != len(self.graph_columns):
            raise ValueError("Graph-column names must be distinct.")
