"""Define word-pair prediction values and providers independently of model loading."""

from collections.abc import Awaitable, Callable, Collection
from typing import NamedTuple, Protocol, runtime_checkable

from search_agent.search.contracts import LinkLookupConstraints, LookupWord
from sqlalchemy.ext.asyncio import AsyncSession


class CostPrediction(NamedTuple):
    """Describe one ordered word pair."""

    cost: float
    """Estimated sum of move costs to the target. Training currently gives
    every move cost 1, so predictions represent the number of moves."""
    reachable_probability: float
    """Estimated probability in [0, 1] that a route exists."""


type TargetBoundCostPredictor = Callable[
    [Collection[LookupWord]], Awaitable[dict[LookupWord, CostPrediction]]
]
"""Predict costs and reachability for source words against one already prepared target."""


@runtime_checkable
class CostPredictor(Protocol):
    """Prepare one target and rules, then predict batches of source words."""

    @property
    def is_lower_bound_on_remaining_cost(self) -> bool:
        """Return True if the predictor never overestimates the remaining cost to the target."""
        ...

    async def bind_target(
        self, target: str, session: AsyncSession, constraints: LinkLookupConstraints
    ) -> TargetBoundCostPredictor:
        """Return a predictor for these rules and target, using the open DB session.

        The returned callable maps source words to cost and reachability.
        Missing language vectors are represented by zero vectors. Graph inputs mark
        words absent from the exported dictionary through the missing-word values
        defined by `GraphFeatureIndex.pairs`.
        """
        ...
