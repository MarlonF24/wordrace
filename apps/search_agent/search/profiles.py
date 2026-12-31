"""Reusable edge constraints for regular and collide game analysis.

Collide excludes the function-word POS tags forbidden by the web game. These
profiles describe graph edges; start/target validation remains the web service's
responsibility. Both modes can use user-selected lexical fields.
"""

from __future__ import annotations

from search_agent.db import GameMode, SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints

# Function words provide shortcuts that collide games deliberately exclude.
COLLIDE_FORBIDDEN_POS = frozenset(
    {
        WinkPosTag.ADP,
        WinkPosTag.AUX,
        WinkPosTag.CCONJ,
        WinkPosTag.DET,
        WinkPosTag.PART,
        WinkPosTag.PRON,
        WinkPosTag.SCONJ,
    }
)
"""Function-word POS tags excluded from Collide moves."""
ALL_POS = frozenset(WinkPosTag)
"""Every supported token POS tag."""
COLLIDE_AVAILABLE_POS = ALL_POS.difference(COLLIDE_FORBIDDEN_POS)
"""POS tags permitted in the standard Collide rule profile."""
GLOSSES_ONLY = frozenset({SelectableLexicalKey.GLOSSES})
"""Rule mask selecting definition-text links."""
ALL_LEXICAL_FIELDS = frozenset(SelectableLexicalKey)
"""Rule mask selecting every supported dictionary field."""


def game_profiles() -> dict[str, EdgeConstraints]:
    """Return lemma/raw and gloss/all-field variants of both game modes."""
    return {
        f"{mode.value}-{fields}-{form}": EdgeConstraints(
            lemmatized=lemmatized,
            available_lexical_fields=lexical_fields,
            available_pos=available_pos,
        )
        for mode, available_pos in (
            (GameMode.REGULAR, ALL_POS),
            (GameMode.COLLIDE, COLLIDE_AVAILABLE_POS),
        )
        for fields, lexical_fields in (
            ("glosses", GLOSSES_ONLY),
            ("all", ALL_LEXICAL_FIELDS),
        )
        for form, lemmatized in (("lemma", True), ("raw", False))
    }
