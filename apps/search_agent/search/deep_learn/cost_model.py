"""Inference-safe cost-model architecture, features, and joint training loss."""

from itertools import accumulate
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch as t
import torch.nn as nn
from jaxtyping import Float

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
)

# Column order is the shared dataset, model, splitting, and ablation contract.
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
    """Per-row outputs for reachable cost and reachability classification.

    ``reachable_logit`` stays in logit space so training can use the stable
    combined sigmoid/BCE operation and inference can threshold it directly.
    """

    cost: CostLabelBatch
    reachable_logit: CostLabelBatch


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


class CostApproximationLoss(nn.Module):
    """Combine reachable-only cost regression with reachability classification."""

    def __init__(
        self, reachability_weight: float = 0.5, balance_reachability: bool = True
    ):
        """Configure the joint loss.

        Args:
            reachability_weight: Multiplier for the reachability BCE term.
            balance_reachability: Whether to balance BCE from batch class counts.
        """
        super().__init__()
        self.reachability_weight = reachability_weight
        self.balance_reachability = balance_reachability
        self.cost_loss_fn = nn.SmoothL1Loss(reduction="none")

    def forward(self, prediction: CostPrediction, labels: CostLabelBatch) -> t.Tensor:
        """Return the scalar joint loss for one labeled batch.

        Args:
            prediction: Cost estimates and raw reachability logits.
            labels: Non-negative costs or the unreachable sentinel.

        Returns:
            Reachable-only SmoothL1 cost loss plus weighted reachability BCE.
        """
        reachable = labels >= REACHABLE_COST_LABEL_MIN
        reachable_count = reachable.sum().clamp_min(1)
        cost_error = self.cost_loss_fn(prediction.cost, labels)
        cost_loss = cost_error.masked_fill(~reachable, 0.0).sum() / reachable_count

        # BCEWithLogitsLoss applies sigmoid internally using a stable formula.
        reachability_target = reachable.to(dtype=prediction.reachable_logit.dtype)
        reachable_examples = reachable.sum().to(dtype=prediction.reachable_logit.dtype)
        unreachable_examples = (
            (~reachable).sum().to(dtype=prediction.reachable_logit.dtype)
        )
        pos_weight = (
            (unreachable_examples / reachable_examples.clamp_min(1)).clamp_min(1.0)
            if self.balance_reachability
            else None
        )
        reachability_loss = nn.functional.binary_cross_entropy_with_logits(
            prediction.reachable_logit,
            reachability_target,
            pos_weight=pos_weight,
        )
        return cost_loss + self.reachability_weight * reachability_loss


class CostApproximation(nn.Module):
    """Predict directed distance and reachability from the shared feature layout."""

    SHARED_WIDTH_FLOOR = 256
    HEAD_WIDTH_FLOOR = 64
    WIDTH_SHRINK_FACTOR = 2
    OUTPUT_WIDTH = 1

    @classmethod
    def load_model(cls, model_path: Path, device: t.device) -> "CostApproximation":
        """Load exported tensor weights onto ``device`` and enable evaluation mode."""
        model = cls()
        parameters = t.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(parameters)
        model.to(device)
        model.eval()
        return model

    def __init__(self) -> None:
        """Build the shared trunk and independent distance and reachability heads."""
        super().__init__()
        shared_widths = self._halving_widths(
            COST_FEATURE_COUNT, self.SHARED_WIDTH_FLOOR
        )
        shared_output_width = shared_widths[-1]
        head_widths = self._halving_widths(shared_output_width, self.HEAD_WIDTH_FLOOR)

        # Attribute names are part of the persisted state-dict key layout.
        self.model = self._mlp(COST_FEATURE_COUNT, shared_widths)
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
