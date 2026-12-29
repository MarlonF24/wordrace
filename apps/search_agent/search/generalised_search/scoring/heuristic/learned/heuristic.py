"""Use a trained model to decide which words search should explore first.

Choose a target and game rules once with bind_target. The returned function
can then score successive groups of words as search discovers them.
"""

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
    """Estimate the remaining moves from each word to a fixed target.

    Start with the predicted move count, treating negative counts as zero.
    A penalty can give less promising words a later turn. For example, with
    a penalty of 4 and a 25% chance of reaching the target, add 3 to the score.
    The target always scores zero. A missing prediction gets not_found_value.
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
        """Use the caller's open database session to prepare and score words.

        Keep the session open while scoring. The penalty must be finite and
        nonnegative. By default a missing prediction scores positive infinity.
        Set is_admissible or is_consistent only if the final scores meet the
        requirements of BoundHeuristic, including penalties and missing values.
        """
        if math.isnan(not_found_value):
            raise ValueError("Missing-prediction priority cannot be NaN.")
        self.is_admissible = is_admissible
        """Whether every score is a lower bound on the actual remaining cost."""
        self.is_consistent = is_consistent
        """Whether following a link can reduce the score by at most the link cost."""
        self.predictor = predictor
        self.session = session
        self.not_found_value = not_found_value
        self.unreachable_penalty = unreachable_penalty

    async def bind_target(
        self, target: LookupWord, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Score words using the same target, direction and allowed links as the search."""
        predict = await self.predictor.bind_target(target, self.session, constraints)

        async def score_words(words: Collection[LookupWord]) -> WordScores:
            """Return a score for every requested word, including those the model missed."""
            # Predict each word once. A low chance of reaching the target adds
            # more of the penalty, but the word keeps its place among the choices.
            predictions = await predict(set(words)) if words else {}
            scores = {
                word: max(0.0, result.cost)
                + self.unreachable_penalty * (1.0 - result.reachable_probability)
                for word, result in predictions.items()
            }

            # Reaching the target costs no further moves, even if its prediction is missing.
            return {
                word: 0.0 if word == target else scores.get(word, self.not_found_value)
                for word in words
            }

        return CallableHeuristic(
            score_words,
            is_admissible=self.is_admissible,
            is_consistent=self.is_consistent,
        )
