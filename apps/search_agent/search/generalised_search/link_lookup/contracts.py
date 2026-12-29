"""Choose a direction once, then apply each game's rules when reading links."""

from typing import Protocol, runtime_checkable

from search_agent.search.contracts import EdgeConstraints

from ..frontier import BoundLinkLookup


@runtime_checkable
class LinkLookup(Protocol):
    """Create a reader for a search that follows links in this direction."""

    def bind_constraints(self, rules: EdgeConstraints) -> BoundLinkLookup:
        """Use these rules for every group of words read during the search."""
        ...
