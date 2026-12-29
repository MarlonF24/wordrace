"""Estimate the cost of reaching a target from each word that search discovers.

For example, after a player clicks “pet”, search can ask how many moves
might remain from “pet” to “cat”. A heuristic answers that question without
counting the moves already spent getting to “pet”.
"""

from collections.abc import Awaitable, Callable, Collection
from typing import Protocol, runtime_checkable

from search_agent.search.contracts import LinkLookupConstraints, LookupWord

type WordScores = dict[LookupWord, float]
"""Heuristic estimates indexed by normalized dictionary keys."""


class BoundHeuristic(Protocol):
    """Estimate costs for one target and one set of rules, chosen by bind_target.

    Search can use any estimate to decide which word to try first, including
    a negative number or infinity. Skipping paths on the strength of an
    estimate requires a guarantee about its accuracy. The two properties
    below describe what the implementation can guarantee for these rules.
    """

    async def __call__(self, words: Collection[LookupWord]) -> WordScores:
        """Return one estimate per requested word."""
        ...

    @property
    def is_admissible(self) -> bool:
        """Can we rely on every estimate being at most the cheapest remaining cost?

        If the best route takes three unit-cost moves, 2 and 3 are allowed
        estimates. An estimate of 4 would break this guarantee.
        """
        return False

    @property
    def is_consistent(self) -> bool:
        """Can the estimate drop by at most the cost of each legal move?

        For a move costing 1, dropping from 4 to 2 breaks this guarantee.
        In general, h(n) <= edge_cost(n,m) + h(m) for every permitted link.
        """
        return False


@runtime_checkable
class Heuristic(Protocol):
    """Choose the destination and allowed moves before scoring groups of words."""

    async def bind_target(
        self, target: LookupWord, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Return a function that estimates the cost from each supplied word to target."""
        ...


class CallableHeuristic(BoundHeuristic):
    """Keep the scoring function and its guarantees together for one search."""

    def __init__(
        self,
        score_words: Callable[[Collection[LookupWord]], Awaitable[WordScores]],
        *,
        is_admissible: bool = False,
        is_consistent: bool = False,
    ) -> None:
        """Use score_words to estimate a cost for every requested word.

        Set the flags only for guarantees the function satisfies across all
        allowed words. Search relies on them without checking the estimates.
        """
        self.score_words = score_words
        """Asynchronous word scorer already prepared for its target and rules."""
        self._is_admissible, self._is_consistent = is_admissible, is_consistent

    async def __call__(self, words: Collection[LookupWord]) -> WordScores:
        return await self.score_words(words)

    @property
    def is_admissible(self) -> bool:
        return self._is_admissible

    @property
    def is_consistent(self) -> bool:
        return self._is_consistent
