"""Define the shared cost and reachability outputs returned by predictors."""

from __future__ import annotations

from dataclasses import dataclass

import torch as t
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    CostLabelBatch,
)

# Bound temporary feature and prediction tensors to this many word pairs per call.
INFERENCE_BATCH_SIZE = 512


@dataclass(frozen=True)
class CostPredictionBatch:
    """Return cost and reachability outputs aligned with the supplied examples.

    Attributes:
        cost: Estimated total cost of the remaining route. Direct regression can
            return any real value. Categorical models average cost-group indices
            using their predicted probabilities. Current generators assign cost 1
            to every move, so their labels equal the number of moves.
        reachable_logit: One score per word pair indicating whether a directed route
            to the target exists. sigmoid(score) converts it to an estimated
            probability. A score of zero gives probability 0.5. Training compares
            the score directly with the known reachable/unreachable answer.
    """

    cost: CostLabelBatch
    reachable_logit: CostLabelBatch


@dataclass(frozen=True)
class CategoricalCostPredictionBatch(CostPredictionBatch):
    """Cost prediction that classifies instances into discrete cost groups rather than predicting a continuous cost value.
        Thus we can include classification logits as an additional field.

    Attributes:
        cost_logits: One score per cost group and example. With 17 groups,
            columns 0–15 represent those integer cost values and column 16 means 16 or more.
            Softmax converts these scores to probabilities. The cost is their
            probability-weighted group index. Reachability is predicted separately.
    """

    cost_logits: t.Tensor
