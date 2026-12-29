"""Measure two kinds of prediction errors across validation or test examples.

For every word pair, check whether the model predicts that a route exists.
Only pairs with a route have a distance we can compare. A label of -1
means unreachable and must never count as a distance of minus one move.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torchmetrics import MeanMetric, MetricCollection, SumMetric
from torchmetrics.classification import BinaryPrecision, BinaryRecall, BinarySpecificity
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score

from ..models.outputs import (
    CostPredictionBatch,
)
from .objectives import (
    CostGroupMAE,
)

VALIDATION_COST_MAE = "val/reachable_cost_mae"
"""Metric name used to select checkpoints by validation cost error."""


class CostMetrics(nn.Module):
    """Accumulate whole-partition prediction errors and reachability decisions.

    Cost metrics use only labels >= 0. Classification includes all rows and
    predicts reachable when the logit is >= 0, equivalent to probability >= 0.5.
    Metrics are computed after all batches so short batches receive the correct
    weight. Undefined regression values are NaN. `metrics_json` writes them as null.
    """

    def __init__(self) -> None:
        """Create independent TorchMetrics states for one evaluation partition."""
        super().__init__()
        self.regression = MetricCollection(
            {
                "reachable_cost_mae": MeanAbsoluteError(),
                "reachable_cost_mse": MeanSquaredError(),
            }
        )
        """Running absolute-error and squared-error statistics."""
        self.r2 = R2Score()
        """State for R², which compares squared error with a constant-mean predictor."""
        self.macro_mae = CostGroupMAE()
        """Equal-weight average of error across observed cost groups.
        See `objectives.CostGroupMAE`."""
        self.bias = MeanMetric()
        """Running mean of predicted cost minus true cost."""
        self.reachable_count = SumMetric()
        """Number of reachable examples accumulated so far."""
        self.classification = MetricCollection(
            {
                "reachability_precision": BinaryPrecision(),
                "reachability_recall": BinaryRecall(),
                "reachability_specificity": BinarySpecificity(),
            }
        )
        """Counts used for precision, recall, and specificity.
        Precision asks how many predicted reachable pairs are reachable. Recall
        asks how many reachable pairs are found. Specificity concerns unreachable
        pairs correctly classified as unreachable."""

    def update(self, prediction: CostPredictionBatch, labels: Tensor) -> None:
        """Add one batch to the metric totals without retaining prediction gradients.

        Args:
            prediction: Cost estimates and reachability logits, one value per row.
            labels: Exact route costs, with -1 marking unreachable pairs. The row order
                must match `prediction`.
        """
        # A zero logit is a 50% probability. Count ties as predicting a route.
        reachable = labels >= 0
        self.macro_mae.update(prediction.cost, labels)
        self.classification.update(prediction.reachable_logit >= 0, reachable)
        self.reachable_count.update(reachable.sum())

        # Only reachable pairs have a distance we can compare with the prediction.
        if reachable.any():
            costs, targets = (
                prediction.cost[reachable].float(),
                labels[reachable].float(),
            )
            self.regression.update(costs, targets)
            self.r2.update(costs, targets)
            self.bias.update(costs - targets)

    def compute(self) -> dict[str, Tensor]:
        """Return named metrics over all accumulated rows.

        Regression reports MAE, R², and population standard deviation of cost
        residuals. With no reachable rows these are NaN. R² is also NaN with only one.
        Undefined classification precision/recall use the metrics' zero convention.
        Calling this method does not clear totals. Call `reset` before a new partition.
        """
        # Compute final partition statistics rather than averaging per-batch scores.
        count = self.reachable_count.compute()
        undefined = torch.full_like(count, float("nan"))
        result = self.classification.compute()
        # Recover residual spread from squared error and bias, or mark regression
        # undefined.
        if count > 0:
            result.update(self.regression.compute())
            result["reachable_cost_residual_std"] = (
                (result.pop("reachable_cost_mse") - self.bias.compute().square())
                .clamp_min(0)
                .sqrt()
            )
        else:
            result.update(
                reachable_cost_mae=undefined, reachable_cost_residual_std=undefined
            )
        result["reachable_cost_r2"] = self.r2.compute() if count >= 2 else undefined
        result["cost_group_mae"] = self.macro_mae.compute()
        result["reachable_rows"] = count
        return result

    def reset(self) -> None:
        """Clear states before the next validation or test pass."""
        for metric in (
            self.regression,
            self.macro_mae,
            self.r2,
            self.bias,
            self.reachable_count,
            self.classification,
        ):
            metric.reset()
