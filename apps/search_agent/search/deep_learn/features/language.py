"""Define the language/rule columns and construct numerical inputs for word pairs.

Every stored feature row uses this column order. Saved weights depend on it.
Graph measurements are defined separately in features.graph."""

from __future__ import annotations

from enum import StrEnum
from itertools import accumulate

import numpy as np
import torch as t
from jaxtyping import Float

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
)


class FeatureGroup(StrEnum):
    """Name the regions of a numerical word-pair row.

    Attributes:
        CURRENT_EMBEDDING: Stored language vector of the source word.
        TARGET_EMBEDDING: Stored language vector of the target word.
        DIFFERENCE_VECTOR: Target vector minus source vector, value by value.
        PRODUCT_VECTOR: Source vector multiplied by target vector, value by value.
        COSINE_SIMILARITY: Dot product divided by the product of vector lengths.
        EUCLIDEAN_DISTANCE: Straight-line distance between the language vectors.
        DOT_PRODUCT: Sum of the elementwise products of the language vectors.
        LEMMATIZED: Flag indicating that clicked words lead to their base forms.
        LEXICAL_FIELD_MASK: Enabled dictionary fields in SelectableLexicalKey order.
        POS_MASK: Allowed parts of speech in WinkPosTag order.
        GRAPH_FEATURES: Appended graph measurements, whose width and ordered names
            are supplied by InputSchema.graph_columns rather than the base layout.

    Values are stable names used in saved schemas and reports. Python code uses
    the enum members so misspelled feature names can be caught by the type checker.
    """

    CURRENT_EMBEDDING = "current_embedding"
    TARGET_EMBEDDING = "target_embedding"
    DIFFERENCE_VECTOR = "difference_vector"
    PRODUCT_VECTOR = "product_vector"
    COSINE_SIMILARITY = "cosine_similarity"
    EUCLIDEAN_DISTANCE = "euclidean_distance"
    DOT_PRODUCT = "dot_product"
    LEMMATIZED = "lemmatized"
    LEXICAL_FIELD_MASK = "lexical_field_mask"
    POS_MASK = "pos_mask"
    GRAPH_FEATURES = "graph_features"


# Each group contributes these numbers of columns to one source/target feature row.
# Insertion order determines where those values occur in the row.
# For example, the source vector comes first, followed by the target vector.
# build_cost_features writes this order, and COST_FEATURE_SLICES locates each group
# when training, predicting, separating evaluation examples, or testing feature removal.
COST_FEATURE_WIDTHS: dict[FeatureGroup, int] = {
    FeatureGroup.CURRENT_EMBEDDING: EMBEDDING_DIMENSION,
    FeatureGroup.TARGET_EMBEDDING: EMBEDDING_DIMENSION,
    FeatureGroup.DIFFERENCE_VECTOR: EMBEDDING_DIMENSION,
    FeatureGroup.PRODUCT_VECTOR: EMBEDDING_DIMENSION,
    FeatureGroup.COSINE_SIMILARITY: 1,
    FeatureGroup.EUCLIDEAN_DISTANCE: 1,
    FeatureGroup.DOT_PRODUCT: 1,
    FeatureGroup.LEMMATIZED: 1,
    FeatureGroup.LEXICAL_FIELD_MASK: NUM_SELECTABLE_LEXICAL_KEYS,
    FeatureGroup.POS_MASK: NUM_WINK_POS_TAGS,
}
_feature_offsets = (0, *accumulate(COST_FEATURE_WIDTHS.values()))
COST_FEATURE_SLICES: dict[FeatureGroup, slice] = {
    name: slice(start, stop)
    for name, start, stop in zip(
        COST_FEATURE_WIDTHS, _feature_offsets, _feature_offsets[1:]
    )
}
COST_FEATURE_COUNT = sum(COST_FEATURE_WIDTHS.values())
# Serialize plain strings so tensor bundles remain readable with weights_only=True.
COST_FEATURE_LAYOUT = tuple(
    (group.value, width) for group, width in COST_FEATURE_WIDTHS.items()
)
TARGET_EMBEDDING_COLUMNS = COST_FEATURE_SLICES[FeatureGroup.TARGET_EMBEDDING]
GRAPH_SETTING_COLUMNS = slice(
    COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start, COST_FEATURE_COUNT
)
COST_FEATURE_COSINE_EPSILON = 1e-12

UNREACHABLE_COST_LABEL = -1.0
# Shortest-path costs are non-negative, so negative labels are reserved for
# unreachable pairs and can be masked out of cost-regression terms.
REACHABLE_COST_LABEL_MIN = 0.0

# Shape strings describe tensor dimensions. A leading space keeps a single
# dimension name from being interpreted as a Python type by static tools.
type CostFeatureBatch = Float[t.Tensor, f"batch_size {COST_FEATURE_COUNT}"]
type CostLabelBatch = Float[t.Tensor, " batch_size"]


def write_pair_interactions(
    features: Float[np.ndarray, "batch_size n_features"],
    left_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"],
    right_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"],
) -> None:
    """Write pair geometry into the shared feature-group columns.

    Args:
        features: Matrix with columns matching the shared feature layout.
        left_embedding: Left endpoint embedding for every row.
        right_embedding: Right endpoint embedding for every row.
    """
    left = np.asarray(left_embedding, dtype=np.float32)
    right = np.asarray(right_embedding, dtype=np.float32)

    # Fill the caller-owned feature matrix in fixed-width blocks.
    difference = features[:, COST_FEATURE_SLICES[FeatureGroup.DIFFERENCE_VECTOR]]
    np.subtract(right, left, out=difference)

    product = features[:, COST_FEATURE_SLICES[FeatureGroup.PRODUCT_VECTOR]]
    np.multiply(left, right, out=product)

    # Scalar geometry complements the vector interactions above.
    dot_product = product.sum(axis=1)
    features[:, COST_FEATURE_SLICES[FeatureGroup.COSINE_SIMILARITY].start] = (
        dot_product
        / (
            np.sqrt(np.einsum("ij,ij->i", left, left))
            * np.sqrt(np.einsum("ij,ij->i", right, right))
            + COST_FEATURE_COSINE_EPSILON
        )
    )
    features[:, COST_FEATURE_SLICES[FeatureGroup.EUCLIDEAN_DISTANCE].start] = np.sqrt(
        np.einsum("ij,ij->i", difference, difference)
    )
    features[:, COST_FEATURE_SLICES[FeatureGroup.DOT_PRODUCT].start] = dot_product


def build_cost_features(
    current_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"],
    target_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"],
    lemmatized: bool,
    lexical_field_mask: Float[np.ndarray, f"{NUM_SELECTABLE_LEXICAL_KEYS}"],
    pos_mask: Float[np.ndarray, f"{NUM_WINK_POS_TAGS}"],
) -> CostFeatureBatch:
    """Build model inputs from endpoint embeddings and graph settings.

    Args:
        current_embedding: Current-word embedding for each candidate row.
        target_embedding: Target-word embedding aligned with each candidate.
        lemmatized: Whether the graph uses lemmatized link targets.
        lexical_field_mask: Enabled lexical fields in enum declaration order.
        pos_mask: Enabled POS tags in enum declaration order.

    Returns:
        Float tensor using the feature layout shared by training and inference.
    """
    current = np.asarray(current_embedding, dtype=np.float32)
    target = np.asarray(target_embedding, dtype=np.float32)
    features = np.empty((current.shape[0], COST_FEATURE_COUNT), dtype=np.float32)
    # Fill named groups so generation, inference, and analysis share the layout.
    features[:, COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING]] = current
    features[:, COST_FEATURE_SLICES[FeatureGroup.TARGET_EMBEDDING]] = target
    write_pair_interactions(features, current, target)
    features[:, COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED]] = float(lemmatized)
    features[:, COST_FEATURE_SLICES[FeatureGroup.LEXICAL_FIELD_MASK]] = (
        lexical_field_mask
    )
    features[:, COST_FEATURE_SLICES[FeatureGroup.POS_MASK]] = pos_mask
    return t.from_numpy(features)
