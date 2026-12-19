"""Distance objectives and training-only weights for controlled comparisons."""

from typing import Annotated, Literal

import torch
from pydantic import BaseModel, Field, NonNegativeFloat
from torch import Tensor, nn
from torchmetrics import Metric

from search_agent.search.deep_learn.cost_model import CostPrediction

# The last bin pools larger distances; exact costs remain regression targets.
DISTANCE_BIN_MAX = 16


class ObjectiveSettings(BaseModel, extra="forbid", frozen=True):
    """Select regression loss and optional emphasis on rare training distances.

    Weighting uses sqrt(max_count/bin_count), capped by max_distance_weight.
    Reachability class balance is unchanged. No validation/test counts are used.
    """

    regression: Literal["smooth_l1", "mse"] = "smooth_l1"
    balance_distances: bool = False
    max_distance_weight: Annotated[float, Field(ge=1)] = 4.0
    reachability_weight: NonNegativeFloat = 0.5
    balance_reachability: bool = True


def distance_weights(labels: Tensor, settings: ObjectiveSettings) -> Tensor:
    """Fit bounded distance-bin weights from training labels only."""
    reachable = labels[labels >= 0].long().clamp_max(DISTANCE_BIN_MAX)
    counts = torch.bincount(reachable, minlength=DISTANCE_BIN_MAX + 1).float()
    if not settings.balance_distances:
        return torch.ones_like(counts)
    return (
        (counts.max() / counts.clamp_min(1))
        .sqrt()
        .clamp_max(settings.max_distance_weight)
    )


class DistanceObjective(nn.Module):
    """Combine weighted reachable-distance regression with reachability BCE."""

    weights: Tensor

    def __init__(self, settings: ObjectiveSettings, weights: Tensor) -> None:
        """Store the declared objective and fixed training-derived weights."""
        super().__init__()
        self.settings = settings
        self.register_buffer("weights", weights)

    def forward(self, prediction: CostPrediction, labels: Tensor) -> Tensor:
        """Return a scalar joint loss, excluding unreachable rows from regression."""
        reachable = labels >= 0
        weights = self.weights[labels.clamp(0, DISTANCE_BIN_MAX).long()] * reachable
        if self.settings.regression == "mse":
            errors = nn.functional.mse_loss(prediction.cost, labels, reduction="none")
        else:
            errors = nn.functional.smooth_l1_loss(
                prediction.cost, labels, reduction="none"
            )
        regression = (errors * weights).sum() / weights.sum().clamp_min(1)
        positive_weight = (
            ((~reachable).sum() / reachable.sum().clamp_min(1)).clamp_min(1)
            if self.settings.balance_reachability
            else None
        )
        classification = nn.functional.binary_cross_entropy_with_logits(
            prediction.reachable_logit, reachable.float(), pos_weight=positive_weight
        )
        return regression + self.settings.reachability_weight * classification


class DistanceMacroMAE(Metric):
    """Average distance MAE equally across observed reachable distance bins.

    This complements ordinary MAE, which gives each row equal weight. Bins are
    0 through 15 and 16-or-more; empty bins do not contribute. The accumulation
    uses deterministic reductions and supports TorchMetrics state management.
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
        """Add reachable rows using the same fixed bins as distance weighting."""
        reachable = labels >= 0
        membership = (
            nn.functional.one_hot(
                labels.clamp(0, DISTANCE_BIN_MAX).long(), DISTANCE_BIN_MAX + 1
            ).double()
            * reachable[:, None]
        )
        self.errors += (membership * (predictions - labels).abs()[:, None]).sum(0)
        self.counts += membership.sum(0)

    def compute(self) -> Tensor:
        """Return equal-bin MAE, or NaN if no reachable rows were observed."""
        present = self.counts > 0
        return (self.errors[present] / self.counts[present]).mean().float()
