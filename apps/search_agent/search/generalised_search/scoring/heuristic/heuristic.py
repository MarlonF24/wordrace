"""Define fixed-target heuristic contracts independently of implementations.

A heuristic estimates path-independent remaining cost between words under fixed
lookup constraints. Scorers combine those estimates with live search context.
"""

from collections.abc import Awaitable, Callable, Collection
from typing import Protocol, runtime_checkable

from search_agent.search.contracts import LinkLookupConstraints, LookupWord

type WordScores = dict[LookupWord, float]
"""Heuristic estimates indexed by normalized dictionary keys."""


class BoundHeuristic(Protocol):
    """Estimate remaining costs to a fixed target, with explicit bound promises.

    Signed estimates and infinity are allowed for ordering. The true remaining
    cost is zero at the target. Admissibility and consistency are implementation
    promises about these fixed traversal rules, not properties established by training.
    """

    async def __call__(self, words: Collection[LookupWord]) -> WordScores:
        """Return one estimate per requested word."""
        ...

    @property
    def is_admissible(self) -> bool:
        """Whether every estimate is at most the true shortest remaining cost."""
        return False

    @property
    def is_consistent(self) -> bool:
        """Whether h(n) <= edge_cost(n,m) + h(m) for every permitted edge."""
        return False


@runtime_checkable
class Heuristic(Protocol):
    """Prepare path-independent h(source_word, target_word) for fixed lookup rules."""

    async def bind_target(
        self, target: LookupWord, constraints: LinkLookupConstraints
    ) -> BoundHeuristic:
        """Prepare reusable target inputs; return a batch estimator for source words."""
        ...


class CallableHeuristic(BoundHeuristic):
    """Attach bound promises to one prepared async word-scoring callable."""

    def __init__(
        self,
        score_words: Callable[[Collection[LookupWord]], Awaitable[WordScores]],
        *,
        is_admissible: bool = False,
        is_consistent: bool = False,
    ) -> None:
        """Retain a prepared estimator and its declared mathematical guarantees.

        score_words must return an estimate for every requested word. The guarantee
        flags describe this callable under its bound target and lookup rules; they
        are supplied by its implementation rather than inferred from its outputs."""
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
