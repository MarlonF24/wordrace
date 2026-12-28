"""Adapt one learned word-pair predictor to the fixed-target heuristic interface."""

import math
from collections.abc import Collection

from pydantic import NonNegativeFloat, validate_call
from search_agent.environment import CALL_VALIDATION
from search_agent.search.contracts import (
    Finite,
    LinkLookupConstraints,
    LookupWord,
)
from sqlalchemy.ext.asyncio import AsyncSession

from ..heuristic import BoundHeuristic, CallableHeuristic, Heuristic, WordScores
from .contracts import CostPredictor


class PredictedCostHeuristic(Heuristic):
    """Convert one prepared model's path costs and reachability into ordering scores.

    Missing predictions use not_found_value. Predictions are clipped at zero and
    adjusted by unreachable_penalty * (1 - reachable_probability). Neither this
    adjustment nor learned predictions establish a bound. Session lifetime belongs
    to assembly; the model and immutable feature assets can be shared.
    """

    @validate_call(config=CALL_VALIDATION)
    def __init__(
        self,
        predictor: CostPredictor,
        session: AsyncSession,
        not_found_value: float = math.inf,
        unreachable_penalty: Finite[NonNegativeFloat] = 0.0,
        *,
        is_admissible: bool = False,
        is_consistent: bool = False,
    ) -> None:
        """Retain the predictor and request session without loading target features.

        not_found_value orders words for which the predictor returns no estimate.
        unreachable_penalty adds cost units in proportion to predicted unreachability;
        it must be finite and nonnegative. NaN missing-value priorities are rejected.
        is_admissible and is_consistent assert the BoundHeuristic contracts for the
        final scores after those transformations. Training does not verify them.
        """
        if math.isnan(not_found_value):
            raise ValueError("Missing-prediction priority cannot be NaN.")
        self.is_admissible = is_admissible
        """Caller assertion about final estimates, including penalties and missing values."""
        self.is_consistent = is_consistent
        """Caller assertion of the edge inequality for final estimates under bound rules."""
        self.predictor = predictor
        """Prepared model provider used for cost and reachability estimates."""
        self.session, self.not_found_value, self.unreachable_penalty = (
            session,
            not_found_value,
            unreachable_penalty,
        )
        """session: Caller-managed session used while preparing and scoring word features.

        not_found_value: Score assigned when the predictor returns no estimate for a word.

        unreachable_penalty: Nonnegative cost units added in proportion to predicted unreachability."""

    async def bind_target(
        self, target: LookupWord, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Prepare one target with the frontier's authoritative traversal constraints."""
        predict = await self.predictor.bind_target(target, self.session, constraints)

        async def score_words(words: Collection[LookupWord]) -> WordScores:
            """Score distinct requested words without pruning on model confidence."""
            predictions = await predict(set(words)) if words else {}
            scores = {
                word: max(0.0, result.cost)
                + self.unreachable_penalty * (1.0 - result.reachable_probability)
                for word, result in predictions.items()
            }
            return {
                word: 0.0 if word == target else scores.get(word, self.not_found_value)
                for word in words
            }

        return CallableHeuristic(
            score_words,
            is_admissible=self.is_admissible,
            is_consistent=self.is_consistent,
        )
