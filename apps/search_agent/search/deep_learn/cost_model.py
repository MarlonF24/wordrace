"""Define the serving baseline and the shared numeric inputs for each word pair.

Each feature row contains source and target word vectors, their numeric
relationships, and game-rule flags. The column order is defined once by
COST_FEATURE_WIDTHS/COST_FEATURE_SLICES and is reused by generation, prediction,
partitioning, and ablation. Changing that order changes what saved weights mean.

The difference vector is target minus source. Product is elementwise
multiplication. Scalar features measure cosine similarity, Euclidean distance,
and dot product. The remaining fields encode displayed/base-form links and
selected dictionary sections/contextual token tags in enum declaration order.

This module imports no Lightning or TorchMetrics, so the serving model can be
loaded without training dependencies. Experimental architectures and their
metadata-bearing bundles are defined separately in models.py.
"""

from __future__ import annotations

from itertools import accumulate
from pathlib import Path
from typing import NamedTuple, Protocol, Self

import numpy as np
import torch as t
import torch.nn as nn
from jaxtyping import Float

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
)

# Each item gives the number of input columns used to describe one aspect of a
# source/target word pair. Insertion order determines where these values go in a row.
# For example, the source vector comes first, followed by the target vector.
# build_cost_features writes this order, and COST_FEATURE_SLICES locates each group
# when training, predicting, separating evaluation examples, or testing feature removal.
COST_FEATURE_WIDTHS = {
    "current_embedding": EMBEDDING_DIMENSION,
    "target_embedding": EMBEDDING_DIMENSION,
    "difference_vector": EMBEDDING_DIMENSION,
    "product_vector": EMBEDDING_DIMENSION,
    "cosine_similarity": 1,
    "euclidean_distance": 1,
    "dot_product": 1,
    "lemmatized": 1,
    "lexical_field_mask": NUM_SELECTABLE_LEXICAL_KEYS,
    "pos_mask": NUM_WINK_POS_TAGS,
}
_feature_offsets = (0, *accumulate(COST_FEATURE_WIDTHS.values()))
COST_FEATURE_SLICES = {
    name: slice(start, stop)
    for name, start, stop in zip(
        COST_FEATURE_WIDTHS, _feature_offsets, _feature_offsets[1:]
    )
}
COST_FEATURE_COUNT = sum(COST_FEATURE_WIDTHS.values())
TARGET_EMBEDDING_COLUMNS = COST_FEATURE_SLICES["target_embedding"]
GRAPH_SETTING_COLUMNS = slice(
    COST_FEATURE_SLICES["lemmatized"].start, COST_FEATURE_COUNT
)
COST_FEATURE_COSINE_EPSILON = 1e-12

UNREACHABLE_COST_LABEL = -1.0
# Shortest-path costs are non-negative, so negative labels are reserved for
# unreachable pairs and can be masked out of cost-regression terms.
REACHABLE_COST_LABEL_MIN = 0.0

type CostFeatureBatch = Float[t.Tensor, f"batch_size {COST_FEATURE_COUNT}"]
type CostLabelBatch = Float[t.Tensor, "batch_size"]


class CostPrediction(NamedTuple):
    """Return distance and reachability outputs aligned with the supplied examples.

    Attributes:
        cost: Estimated number of directed moves remaining from each source word
            to its target word. Direct distance models can return any real value.
            Models with distance_logits average the distance-group indices using
            their predicted probabilities. This estimate can be above or below
            the actual shortest route length.
        reachable_logit: One score per word pair indicating whether a directed route
            to the target exists. sigmoid(score) converts it to an estimated
            probability. A score of zero gives probability 0.5. Training compares
            the score directly with the known reachable/unreachable answer.
        distance_logits: Optional matrix with one row per word pair and one score
            per possible distance group. With 17 columns, columns 0 through 15
            represent those exact numbers of moves. Column 16 represents every
            distance of 16 moves or more. Applying softmax across a row turns its
            scores into probabilities for these groups. Reachability is predicted
            separately by reachable_logit. Models that predict a distance directly
            leave this field as None. See ModelSettings.distance_categories in
            models.py for how these probabilities produce the cost estimate.
    """

    cost: CostLabelBatch
    reachable_logit: CostLabelBatch
    distance_logits: t.Tensor | None = None


class CostPredictor(Protocol):
    """Expose prediction, device placement, and evaluation mode for analysis."""

    def __call__(self, features: t.Tensor) -> CostPrediction:
        """Predict the word pairs described by features.

        Args:
            features: Float matrix in the predictor's expected base/graph column order.

        Returns:
            CostPrediction vectors with the same number and order of examples.
        """
        ...

    def to(self, device: t.device) -> Self:
        """Move model state to the requested execution device."""
        ...

    def eval(self) -> Self:
        """Disable training-only behavior for prediction."""
        ...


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
    difference = features[:, COST_FEATURE_SLICES["difference_vector"]]
    np.subtract(right, left, out=difference)

    product = features[:, COST_FEATURE_SLICES["product_vector"]]
    np.multiply(left, right, out=product)

    # Scalar geometry complements the vector interactions above.
    dot_product = product.sum(axis=1)
    features[:, COST_FEATURE_SLICES["cosine_similarity"].start] = dot_product / (
        np.sqrt(np.einsum("ij,ij->i", left, left))
        * np.sqrt(np.einsum("ij,ij->i", right, right))
        + COST_FEATURE_COSINE_EPSILON
    )
    features[:, COST_FEATURE_SLICES["euclidean_distance"].start] = np.sqrt(
        np.einsum("ij,ij->i", difference, difference)
    )
    features[:, COST_FEATURE_SLICES["dot_product"].start] = dot_product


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
    features[:, COST_FEATURE_SLICES["current_embedding"]] = current
    features[:, COST_FEATURE_SLICES["target_embedding"]] = target
    write_pair_interactions(features, current, target)
    features[:, COST_FEATURE_SLICES["lemmatized"]] = float(lemmatized)
    features[:, COST_FEATURE_SLICES["lexical_field_mask"]] = lexical_field_mask
    features[:, COST_FEATURE_SLICES["pos_mask"]] = pos_mask
    return t.from_numpy(features)


class CostApproximation(nn.Module):
    """Predict directed move count and reachability using fully connected layers.

    A shared sequence processes each row, then separate heads produce the two
    CostPrediction outputs. The default width and parameter names are the contract
    used by plain serving-weight files.

    Attributes:
        SHARED_WIDTH_FLOOR: Stop halving shared-layer widths once a width is at most
            this threshold. A final width can therefore be smaller than the threshold.
        HEAD_WIDTH_FLOOR: Corresponding stopping threshold for prediction-head widths.
        WIDTH_SHRINK_FACTOR: Divisor used when creating the next narrower hidden layer.
        OUTPUT_WIDTH: One scalar output per head and example.
        model: Shared feature-processing layers.
        cost_head: Layers producing the remaining-distance estimate.
        reachable_head: Layers producing the raw reachability logit.
    """

    SHARED_WIDTH_FLOOR = 256
    HEAD_WIDTH_FLOOR = 64
    WIDTH_SHRINK_FACTOR = 2
    OUTPUT_WIDTH = 1

    @classmethod
    def load_model(cls, model_path: Path, device: t.device) -> "CostApproximation":
        """Load a plain baseline state dictionary and disable training behavior.

        Args:
            model_path: File containing CostApproximation's parameter tensors with the
                default input layout. It is not a full training checkpoint or an
                experimental bundle from models.export_model.
            device: PyTorch device for the restored weights and subsequent inputs.

        Returns:
            Baseline model in evaluation mode. Missing or incompatible files/parameter
            shapes are rejected by PyTorch's normal loading checks.
        """
        model = cls()
        parameters = t.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(parameters)
        model.to(device)
        model.eval()
        return model

    def __init__(self, input_feature_count: int = COST_FEATURE_COUNT) -> None:
        """Construct the baseline layers for a declared feature width.

        Args:
            input_feature_count: Number of numeric columns consumed by the first layer.
                The default matches COST_FEATURE_COUNT and the serving checkpoint.
                Experimental feature removal/appending supplies another selected width.
        """
        super().__init__()
        shared_widths = self._halving_widths(
            input_feature_count, self.SHARED_WIDTH_FLOOR
        )
        shared_output_width = shared_widths[-1]
        head_widths = self._halving_widths(shared_output_width, self.HEAD_WIDTH_FLOOR)

        # Attribute names are part of the persisted state-dict key layout.
        self.model = self._mlp(input_feature_count, shared_widths)
        self.cost_head = self._mlp(
            shared_output_width, [*head_widths[1:], self.OUTPUT_WIDTH]
        )
        self.reachable_head = self._mlp(
            shared_output_width, [*head_widths[1:], self.OUTPUT_WIDTH]
        )

    @classmethod
    def _halving_widths(cls, input_width: int, floor: int) -> list[int]:
        """Return hidden widths that halve until reaching ``floor``.

        Args:
            input_width: Width before the first generated layer.
            floor: Smallest generated width.

        Returns:
            Monotonically shrinking widths, including ``input_width``.
        """
        widths = [input_width]
        while widths[-1] > floor:
            widths.append(widths[-1] // cls.WIDTH_SHRINK_FACTOR)
        return widths

    @staticmethod
    def _mlp(input_width: int, output_widths: list[int]) -> nn.Sequential:
        """Build a ReLU MLP ending at the last requested width.

        Args:
            input_width: Width consumed by the first linear layer.
            output_widths: Output width for every successive linear layer.

        Returns:
            Sequential linear network with ReLUs between layers.
        """
        layers: list[nn.Module] = []
        for width in output_widths:
            layers.append(nn.Linear(input_width, width))
            if width != output_widths[-1]:
                layers.append(nn.ReLU())
            input_width = width
        return nn.Sequential(*layers)

    def forward(self, input: t.Tensor) -> CostPrediction:
        """Return one cost and raw reachability logit for each input row."""
        features = self.model(input)
        return CostPrediction(
            cost=self.cost_head(features).squeeze(-1),
            reachable_logit=self.reachable_head(features).squeeze(-1),
        )
