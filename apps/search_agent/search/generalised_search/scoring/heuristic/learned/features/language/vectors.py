"""Calculate language-vector comparisons in the shared numerical input layout."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float
from search_agent.db import EMBEDDING_DIMENSION
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine_similarity

# Stabilize cosine division for absent or zero-length language vectors.
COSINE_NORM_EPSILON = 1e-12
"""Minimum vector-length denominator used to avoid division by zero in cosine similarity."""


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

    # Scalar geometry complements the vector interactions above.
    dot_product = np.vecdot(left, right)
    features[:, COST_FEATURE_SLICES[FeatureGroup.COSINE_SIMILARITY].start] = (
        dot_product
        / (
            np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            + COSINE_NORM_EPSILON
        )
    )
    features[:, COST_FEATURE_SLICES[FeatureGroup.EUCLIDEAN_DISTANCE].start] = (
        np.linalg.norm(difference, axis=1)
    )
    features[:, COST_FEATURE_SLICES[FeatureGroup.DOT_PRODUCT].start] = dot_product


def cosine_similarity(
    candidate_embeddings: Float[np.ndarray, "rows dims"],
    target_embedding: Float[np.ndarray, " dims"],
) -> Float[np.ndarray, " rows"]:
    """Measure the alignment of each candidate meaning vector with the target.

    Args:
        candidate_embeddings: Two-dimensional array with one candidate embedding per row.
        target_embedding: One target vector with the same number of columns.

    Returns:
        Similarity per row: aligned nonzero vectors approach 1, opposite directions
        approach -1. Zero vectors receive similarity zero, using scikit-learn's
        normalization rules. This helper serves the embedding heuristic. Learned
        input features retain their stored denominator convention in write_pair_interactions.
    """
    # Calculate one similarity per candidate, rather than a matrix of all candidate pairs.
    return pairwise_cosine_similarity(
        candidate_embeddings, target_embedding.reshape(1, -1)
    ).ravel()
