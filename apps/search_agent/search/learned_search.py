"""Apply objective-specific search priorities using one configured word-pair predictor."""

from __future__ import annotations

from search_agent.search.contracts import (
    CollideSearchResult,
    EdgeConstraints,
    RegularSearchResult,
    SearchPolicies,
    SearchPolicy,
)
from search_agent.search.deep_learn.serving.predictor import WordPairPredictor
from search_agent.search.scoring import (
    LearnedCostHeuristic,
    make_policy_scorer,
)
from search_agent.search.search import GeneralizedShortestPathSearch

# The immutable default permits every field/POS and follows base-form links.
DEFAULT_EDGE_CONSTRAINTS = EdgeConstraints()


class LearnedSearch:
    """Construct the selected regular/Collide search policy for each operation.

    Attributes:
        predictor: The single fitted model used for word-pair estimates.
        policies: Validated ordering choices for the two different objectives.
    """

    def __init__(self, predictor: WordPairPredictor, policies: SearchPolicies) -> None:
        """Bind a prepared predictor and the policies recorded with its serving bundle."""
        self.predictor, self.policies = predictor, policies

    def _algorithm(
        self, policy: SearchPolicy, max_expansions: int
    ) -> GeneralizedShortestPathSearch:
        """Use the expansion budget as the path ceiling and avoid unused model calls."""
        scorer = make_policy_scorer(
            LearnedCostHeuristic(
                self.predictor, unreachable_penalty=policy.unreachable_penalty
            ),
            policy,
        )
        return GeneralizedShortestPathSearch(
            scorer=scorer,
            max_cost=max_expansions + 1,
            balance_collide_lanes=policy.balance_collide_lanes,
        )

    async def search_regular(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
        max_expansions: int = 1000,
    ) -> RegularSearchResult | None:
        """Find a legal directed route with the bundle's regular-search priorities."""
        return await self._algorithm(
            self.policies.regular, max_expansions
        ).search_regular(start, target, edge_constraints, max_expansions)

    async def search_collide(
        self,
        start: str,
        target: str,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
        max_expansions: int = 1000,
    ) -> CollideSearchResult | None:
        """Find a common descendant with the bundle's Collide priorities and lane balance."""
        return await self._algorithm(
            self.policies.collide, max_expansions
        ).search_collide(start, target, edge_constraints, max_expansions)
