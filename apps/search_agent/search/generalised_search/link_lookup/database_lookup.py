"""Find the words someone could click in the current dictionary.

Read the links recorded when the dictionary was processed. This lookup
doesn't check that a destination has its own entry. The saved graph
includes only links between words in the exported vocabulary.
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
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..contracts import SearchLink
from ..frontier import BoundLinkLookup, LinkBatch
from .contracts import LinkLookup

type StoredLinks = dict[str, dict[str, dict[str, list[str]]]]
"""Destinations stored for one word, grouped by form, section and part of speech.

If a definition contains "She eats fruit", links["word"]["glosses"]["VERB"]
includes "eats" and links["lemma"]["glosses"]["VERB"] includes "eat".
A missing key contributes no moves.
"""
_STORED_LINKS: TypeAdapter[StoredLinks] = TypeAdapter(StoredLinks)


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
        """Return the destinations for each source word found in the database.

        A missing entry has no key in the result. An entry with no allowed
        links has a key whose value is an empty tuple.
        """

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

            # Keep a destination once even if it occurs in several sections or spellings.
            targets: set[str] = set()
            for field in self.constraints.available_lexical_fields:
                pos_links = lexical_fields.get(field.value, {})

                # Check how the word was used in this section of the source entry.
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
        """Reuse the caller's open session for every batch."""
        self.session = session
        """Caller-managed database session shared by rule-specific readers."""

    def bind_constraints(self, rules: EdgeConstraints) -> BoundDatabaseLinkLookup:
        """Follow outgoing links under these rules for the rest of the search."""
        return BoundDatabaseLinkLookup(
            self.session,
            LinkLookupConstraints.from_rules(rules, EdgeDirection.OUTGOING),
        )
