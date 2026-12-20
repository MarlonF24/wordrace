"""Define how distance and reachability errors train a word-pair model.

A reachable pair has a nonnegative distance label. -1 means unreachable. Only
reachable pairs contribute to distance regression. All pairs contribute to the
binary reachability loss. Training can give rare distances more weight, while
`DistanceMacroMAE` separately measures how well each observed distance group
is predicted. Distance weights must be fitted on training labels only.
"""

from __future__ import annotations

from typing import Annotated, Literal

import torch
from pydantic import BaseModel, Field, NonNegativeFloat
from torch import Tensor, nn
from torchmetrics import Metric

from search_agent.search.deep_learn.models.outputs import CostPrediction

# Group distances of 16 or more when counting rare distances. The distance
# regression still compares predictions with their original, uncapped labels.
DISTANCE_BIN_MAX = 16


class ObjectiveSettings(BaseModel, extra="forbid", frozen=True):
    """Choose which prediction mistakes contribute to training and how much they matter.

    A loss is a numeric penalty that training tries to reduce. Distance prediction,
    reachability prediction and comparisons between next moves contribute separate
    penalties. Their weight settings multiply each penalty before adding them.

    Attributes:
        regression: "smooth_l1" uses a quadratic error near zero and linear growth
            for errors of at least one move. "mse" squares every distance error and
            therefore penalizes large mistakes more strongly.
        balance_distances: Give rare training-distance bins more weight. False gives
            each reachable training row equal weight.
        max_distance_weight: Upper limit for the rare-distance multiplier, at least
            one. The uncapped multiplier is sqrt(largest_bin_count / this_bin_count).
        reachability_weight: Multiplier for binary reachability loss before adding
            it to distance loss. Zero leaves the classifier untrained, so its outputs
            should not be interpreted as learned reachability estimates.
        balance_reachability: Upweight reachable rows when they are the minority
            within a batch. Uses max(unreachable_count / reachable_count, 1). It
            does not downweight reachable rows when they are the majority.
        regression_weight: Multiplier of the error between predicted and actual
            move counts for reachable pairs. Lower values reduce this penalty
            relative to the other training penalties.
        distance_classification_weight: Multiplier of the penalty for assigning
            low probability to the correct distance group. For example, a route of
            four moves should receive high probability in group 4. Requires
            CostPrediction.distance_logits and ModelSettings.distance_categories.
        ranking_weight: Multiplier of the penalty for predicting the wrong order
            between two legal next words from the same parent word. A next word
            with a shorter true route should receive a smaller predicted distance.
            Zero skips the extra predictions needed for these comparisons.
        ranking_margin: Minimum desired difference between predicted distances
            for two choices with unequal true distances. A value of 1 requires
            the worse choice to have a predicted distance at least one move larger.
            Equal true distances and unreachable choices contribute no ranking penalty.
    """

    regression: Literal["smooth_l1", "mse"] = "smooth_l1"
    balance_distances: bool = False
    max_distance_weight: Annotated[float, Field(ge=1)] = 4.0
    reachability_weight: NonNegativeFloat = 0.5
    balance_reachability: bool = True
    regression_weight: NonNegativeFloat = 1.0
    distance_classification_weight: NonNegativeFloat = 0.0
    ranking_weight: NonNegativeFloat = 0.0
    ranking_margin: NonNegativeFloat = 1.0


def distance_weights(labels: Tensor, settings: ObjectiveSettings) -> Tensor:
    """Calculate the fixed weight for each distance bin from training labels.

    Args:
        labels: Training label vector. Negative labels are excluded from counts.
        settings: Whether to balance distances and how large weights may become.

    Returns:
        A float tensor indexed by integer distances 0 through 15, with the last
        index pooling 16 or more moves. Disabled balancing returns ones. Empty bins
        use a count of one when calculating their bounded weight.

    Example:
        If distance 4 appears 400 times and distance 7 appears 100 times, their
        uncapped weights are 1 and 2. Validation/test frequencies must not enter
        this calculation.
    """
    # Count only actual distances. Pool long routes without changing their labels.
    reachable = labels[labels >= 0].long().clamp_max(DISTANCE_BIN_MAX)
    counts = torch.bincount(reachable, minlength=DISTANCE_BIN_MAX + 1).float()
    # Equal row influence is the control. Rare-distance emphasis is optional.
    if not settings.balance_distances:
        return torch.ones_like(counts)
    # Increase weights for rarer bins, limiting the influence of tiny groups.
    return (
        (counts.max() / counts.clamp_min(1))
        .sqrt()
        .clamp_max(settings.max_distance_weight)
    )


class DistanceObjective(nn.Module):
    """Combine reachable-distance errors with binary reachability errors.

    Attributes:
        settings: Loss choices and weighting rules from `ObjectiveSettings`.
        weights: Fixed vector returned by `distance_weights`, stored as a model
            buffer so it follows device moves and is retained in full checkpoints.
    """

    weights: Tensor

    def __init__(self, settings: ObjectiveSettings, weights: Tensor) -> None:
        """Store the error rules and weights fitted from training labels.

        Args:
            settings: Selects regression form and the reachability-loss multiplier.
            weights: One multiplier for each distance bin, in `distance_weights` order.
                These values are fixed during optimization, not learned parameters.
        """
        super().__init__()
        self.settings = settings
        self.register_buffer("weights", weights)

    def forward(self, prediction: CostPrediction, labels: Tensor) -> Tensor:
        """Calculate one differentiable combined loss for a batch.

        Args:
            prediction: Aligned distance estimates and raw reachability logits.
            labels: Exact distance labels. -1 denotes an unreachable pair.

        Returns:
            Weighted mean regression error plus `settings.reachability_weight` times
            binary cross entropy. Weights normalize the reachable regression term.
            An all-unreachable batch contributes zero regression loss without dividing
            by zero. Classification still uses all rows.
        """
        # Use the fixed bin weights only on reachable rows. -1 is not a distance target.
        reachable = labels >= 0
        weights = self.weights[labels.clamp(0, DISTANCE_BIN_MAX).long()] * reachable
        # Choose how distance errors grow before averaging them with those weights.
        if self.settings.regression == "mse":
            errors = nn.functional.mse_loss(prediction.cost, labels, reduction="none")
        else:
            errors = nn.functional.smooth_l1_loss(
                prediction.cost, labels, reduction="none"
            )
        regression = (errors * weights).sum() / weights.sum().clamp_min(1)
        # Rebalance reachable classification examples only when they are the minority.
        positive_weight = (
            ((~reachable).sum() / reachable.sum().clamp_min(1)).clamp_min(1)
            if self.settings.balance_reachability
            else None
        )
        # Use raw logits for stable binary loss, including unreachable examples.
        classification = nn.functional.binary_cross_entropy_with_logits(
            prediction.reachable_logit, reachable.float(), pos_weight=positive_weight
        )
        # Train distance groups on reachable rows. Assign every distance at or above
        # the configured maximum to the final group.
        categorical = prediction.cost.sum() * 0
        if self.settings.distance_classification_weight:
            if prediction.distance_logits is None:
                raise ValueError("Distance classification requires category logits.")
            targets = labels.clamp(0, prediction.distance_logits.shape[-1] - 1).long()
            errors = nn.functional.cross_entropy(
                prediction.distance_logits, targets, reduction="none"
            )
            categorical = (errors * weights).sum() / weights.sum().clamp_min(1)
        return (
            self.settings.regression_weight * regression
            + self.settings.reachability_weight * classification
            + self.settings.distance_classification_weight * categorical
        )


def legal_move_ranking_loss(
    cost: Tensor,
    labels: Tensor,
    partner_cost: Tensor,
    partner_labels: Tensor,
    margin: float,
) -> Tensor:
    """Penalize reversed ordering between two legal next words from one parent.

    Both rows must share the parent, goal and game rules. Generation records that
    relationship. Only reachable comparisons with unequal distances contribute.
    A gap of at least margin moves has zero loss. Regression still calibrates
    costs across different goals and search-frontier branches.
    """
    # Ties carry no preferred ordering. Unreachable labels are not numeric distances.
    valid = (labels >= 0) & (partner_labels >= 0) & (labels != partner_labels)
    direction = (labels - partner_labels).sign()
    errors = nn.functional.relu(margin - direction * (cost - partner_cost))
    return (errors * valid).sum() / valid.sum().clamp_min(1)


class DistanceMacroMAE(Metric):
    """Give each observed distance group equal influence on the reported MAE.

    MAE is mean absolute error in moves. Ordinary MAE weights each example equally.
    This metric instead averages the MAE of the nonempty distance bins. Bins are
    0 through 15 and 16-or-more. Unreachable labels and empty bins are excluded.

    Attributes:
        errors: Sum of absolute prediction errors for each distance bin.
        counts: Number of reachable examples observed in each bin. Both states use
            float64 accumulation and are combined across workers by TorchMetrics.

    Example:
        If distance-3 examples have MAE 1 and distance-7 examples have MAE 5, this
        metric is 3 even when distance 3 occurs much more frequently.
    """

    def __init__(self) -> None:
        """Create sums/counts rather than storing every prediction."""
        super().__init__()
        self.add_state(
            "errors",
            default=torch.zeros(DISTANCE_BIN_MAX + 1, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "counts",
            default=torch.zeros(DISTANCE_BIN_MAX + 1, dtype=torch.float64),
            dist_reduce_fx="sum",
        )

    def update(self, predictions: Tensor, labels: Tensor) -> None:
        """Accumulate errors and counts for reachable examples in one batch.

        Args:
            predictions: Predicted distances, one per example, before rounding.
            labels: Aligned exact distances, with negative values excluded. Values of
                16 or more share the final bin. Their original values still determine
                the prediction error.
        """
        # Assign each reachable example to one bin. Unreachable rows contribute zeros.
        reachable = labels >= 0
        membership = (
            nn.functional.one_hot(
                labels.clamp(0, DISTANCE_BIN_MAX).long(), DISTANCE_BIN_MAX + 1
            ).double()
            * reachable[:, None]
        )
        # Keep sums and counts across batches instead of averaging batch-level MAEs.
        self.errors += (membership * (predictions - labels).abs()[:, None]).sum(0)
        self.counts += membership.sum(0)

    def compute(self) -> Tensor:
        """Return equal-bin MAE, or NaN if no reachable rows were observed."""
        # Average only observed bins so empty distances cannot artificially lower MAE.
        present = self.counts > 0
        return (self.errors[present] / self.counts[present]).mean().float()
