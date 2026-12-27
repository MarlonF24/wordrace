"""Read authoritative outgoing token links using an injected database session.

This provider does not require token targets to occur in Words or in a graph
snapshot. Exported arrays are a vocabulary projection of these live links.
"""

from __future__ import annotations

from collections.abc import Collection

from pydantic import TypeAdapter
from search_agent.db.generated.dictionary import Dictionary
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
    LookupWord,
)
from search_agent.search.generalised_search.contracts import SearchLink
from search_agent.search.generalised_search.frontier import BoundLinkLookup, LinkBatch
from search_agent.search.generalised_search.link_lookup.contracts import LinkLookup
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# The generated JSON is form -> dictionary field -> contextual POS -> token strings.
type StoredLinks = dict[str, dict[str, dict[str, list[str]]]]
"""Stored dictionary-field/POS link arrays read before applying traversal rules."""
_STORED_LINKS = TypeAdapter(StoredLinks)


class BoundDatabaseLinkLookup(BoundLinkLookup):
    """Read outgoing neighbors under one immutable set of game rules."""

    def __init__(
        self, session: AsyncSession, constraints: LinkLookupConstraints
    ) -> None:
        """Retain the request-scoped session and the rules used by every batch."""
        self.session = session
        """Open database session used for every neighbor batch in this binding."""
        self._constraints = constraints

    @property
    def constraints(self) -> LinkLookupConstraints:
        return self._constraints

    async def __call__(self, source_words: Collection[LookupWord]) -> LinkBatch:
        """Fetch one outgoing batch; dictionary sources absent from the DB are omitted."""

        # Avoid a database round trip when the expansion batch contains no source words.
        if not source_words:
            return {}

        # Fetch source JSON once for the complete expansion batch.
        rows = await self.session.execute(
            select(Dictionary.word, Dictionary.all_links).where(
                Dictionary.word.in_(source_words)
            )
        )
        result: LinkBatch = {}

        # Validate each stored link document before interpreting its nested labels.
        for row in rows:
            source_word: str = row[0]
            stored: object = row[1]
            links = _STORED_LINKS.validate_python(stored if stored is not None else {})
            lexical_fields = links.get(self.constraints.link_field, {})

            # Apply labels together, then normalize and deduplicate destination keys.
            targets: set[str] = set()
            for field in self.constraints.available_lexical_fields:
                pos_links = lexical_fields.get(field.value, {})

                # Read only token groups permitted by this request's contextual POS mask.
                for pos in self.constraints.available_pos:
                    targets.update(
                        target.lower() for target in pos_links.get(pos.value, ())
                    )
            result[source_word] = tuple(
                SearchLink(target) for target in sorted(targets)
            )
        return result


class DatabaseLinkLookup(LinkLookup):
    """Bind outgoing dictionary reads to rules without owning session lifetime.

    Assembly keeps the injected AsyncSession open for the entire search. Reverse
    traversal is provided by ArrayGraph's incoming and bidirectional factories.
    """

    def __init__(self, session: AsyncSession) -> None:
        """Retain the session supplied by the request's assembly boundary."""
        self.session = session
        """Caller-managed database session shared by rule-specific readers."""

    def bind_constraints(self, rules: EdgeConstraints) -> BoundDatabaseLinkLookup:
        return BoundDatabaseLinkLookup(
            self.session,
            LinkLookupConstraints.from_rules(rules, EdgeDirection.OUTGOING),
        )
