"""Bind direction-configured neighbor providers to request-specific game rules."""

from typing import Protocol, runtime_checkable

from search_agent.search.contracts import EdgeConstraints
from search_agent.search.generalised_search.frontier import BoundLinkLookup


@runtime_checkable
class LinkLookup(Protocol):
    """Prepare rule-specific readers without changing a provider's traversal direction."""

    def bind_constraints(self, rules: EdgeConstraints) -> BoundLinkLookup:
        """Return a reader carrying the exact immutable rules used by its calls."""
        ...
