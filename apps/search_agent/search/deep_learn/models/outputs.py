"""Define the shared distance and reachability outputs returned by predictors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, Protocol, Self

import torch as t

from search_agent.search.deep_learn.features.language import CostLabelBatch
from search_agent.search.deep_learn.models.config import FeatureInputs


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
            leave this field as None. See NeuralSettings.distance_categories in
            models/config.py for how these probabilities produce the cost estimate.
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


@dataclass(frozen=True)
class InferenceModel:
    """Keep a prepared prediction function and its required inputs together.

    Attributes:
        predict: CPU or device-specific callable returning distance/reachability.
        features: Base feature selection and required appended graph width.
        device: Device accepting the callable's input tensors.
        parameter_count: Neural parameter count, or None for classical estimators.
    """

    predict: Callable[[t.Tensor], CostPrediction]
    features: FeatureInputs
    device: t.device
    parameter_count: int | None
