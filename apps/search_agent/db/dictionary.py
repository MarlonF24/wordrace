"""Map the dictionary tables and their shared enum values for Python queries.

The web importer defines the processed JSON shapes in
apps/nextjs_app/src/lib/db/dictionary/types.ts. Dictionary records provide text
for rendering; all_links is a generated index of token strings found in that
text. It does not certify that a token has its own dictionary record or vector.
"""

from __future__ import annotations
from typing import Optional
import enum

from sqlalchemy import (
    CheckConstraint,
    Computed,
    Enum,
    Identity,
    Index,
    Integer,
    PrimaryKeyConstraint,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """SQLAlchemy metadata base for tables in the dictionary schema."""

    pass


class SelectableLexicalKey(str, enum.Enum):
    """Dictionary sections selectable as game rules and graph-edge types.

    Glosses are definition text; examples are usage sentences; categories are subject
    labels. The relation fields contain related terms: hypernyms are broader terms,
    hyponyms narrower terms, holonyms wholes, and meronyms parts. Declaration order
    also defines the numeric field IDs used by the exported graph and feature masks.
    """

    ANTONYMS = "antonyms"
    SYNONYMS = "synonyms"
    HYPERNYMS = "hypernyms"
    HYPONYMS = "hyponyms"
    HOLONYMS = "holonyms"
    MERONYMS = "meronyms"
    DERIVED = "derived"
    RELATED = "related"
    COORDINATE_TERMS = "coordinate_terms"
    GLOSSES = "glosses"
    EXAMPLES = "examples"
    CATEGORIES = "categories"


class WiktionaryPosTag(str, enum.Enum):
    """Source-entry part-of-speech values, such as noun, verb, or phrase.

    These label a whole dictionary entry. They are separate from WinkPosTag, which
    labels individual words in surrounding text and controls clickable-token rules.
    """

    PHRASE = "phrase"
    ADV_PHRASE = "adv_phrase"
    SUFFIX = "suffix"
    INFIX = "infix"
    PREP = "prep"
    ADV = "adv"
    ARTICLE = "article"
    PREP_PHRASE = "prep_phrase"
    CONTRACTION = "contraction"
    INTJ = "intj"
    NAME = "name"
    PRON = "pron"
    POSTP = "postp"
    ADJ = "adj"
    CIRCUMFIX = "circumfix"
    NUM = "num"
    VERB = "verb"
    PROVERB = "proverb"
    CONJ = "conj"
    AFFIX = "affix"
    NOUN = "noun"
    PUNCT = "punct"
    SYMBOL = "symbol"
    PREFIX = "prefix"
    CHARACTER = "character"
    PARTICLE = "particle"
    DET = "det"
    INTERFIX = "interfix"


class WinkPosTag(str, enum.Enum):
    """Contextual tags assigned to displayed words by Wink NLP.

    Values such as NOUN and VERB describe a token's role in its source text, not the
    POS of its destination dictionary entry. Declaration order defines POS feature
    mask columns; it must agree with the web tokenization and exported graph values.
    """

    ADJ = "ADJ"
    ADP = "ADP"
    ADV = "ADV"
    AUX = "AUX"
    CCONJ = "CCONJ"
    DET = "DET"
    INTJ = "INTJ"
    NOUN = "NOUN"
    NUM = "NUM"
    PART = "PART"
    PRON = "PRON"
    PROPN = "PROPN"
    PUNCT = "PUNCT"
    SCONJ = "SCONJ"
    SYM = "SYM"
    VERB = "VERB"
    X = "X"
    SPACE = "SPACE"


class Dictionary(Base):
    """Store processed entries and extracted token links under a lowercase word key.

    Attributes:
        word: Lowercase primary lookup key. Several source entries can share this key.
        lexical_entries: JSON array of processed entries, each with a source POS,
            nested meanings, and optional tokenized sections. See the TypeScript
            LexicalEntry and GlossNode types for the canonical JSON fields.
        all_links: Generated nested JSON: form -> section -> contextual POS -> words.
            Form "w" keeps displayed words and "l" keeps base forms. For example,
            all_links["l"]["glosses"]["VERB"] lists base forms found in definition
            verbs. Extraction reads only lexical_entries; destination existence is
            checked separately by consumers, not by this column.
    """

    __tablename__ = "dictionary"
    __table_args__ = (
        CheckConstraint("word = lower(word)", name="lowercase_word"),
        PrimaryKeyConstraint("word", name="dictionary_pkey"),
        Index("idx_word", "word"),
        {"schema": "dictionary"},
    )

    word: Mapped[str] = mapped_column(Text, primary_key=True)
    lexical_entries: Mapped[dict] = mapped_column(JSONB, nullable=False)
    all_links: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        Computed(
            "flatten_lexical_blob_mapped(lexical_entries, ARRAY['antonyms'::text, 'synonyms'::text, 'hypernyms'::text, 'hyponyms'::text, 'holonyms'::text, 'meronyms'::text, 'derived'::text, 'related'::text, 'coordinate_terms'::text, 'glosses'::text, 'examples'::text, 'categories'::text])",
            persisted=True,
        ),
    )


class DictionaryRaw(Base):
    """Keep source entries before tokenization and definition-tree processing.

    Attributes:
        id: Database-generated import-row identifier, unrelated to graph vertex IDs.
        raw_data: One source entry as JSON, corresponding to the TypeScript RawEntry
            shape. Multiple rows can represent different entries for the same word.
    """

    __tablename__ = "dictionary_raw"
    __table_args__ = (
        PrimaryKeyConstraint("id", name="dictionary_raw_pkey"),
        {"schema": "dictionary"},
    )

    id: Mapped[int] = mapped_column(
        Integer,
        Identity(
            always=True,
            start=1,
            increment=1,
            minvalue=1,
            maxvalue=2147483647,
            cycle=False,
            cache=1,
        ),
        primary_key=True,
    )
    raw_data: Mapped[dict] = mapped_column(JSONB, nullable=False)


class DummyTable(Base):
    """Retain enum types in the dictionary database schema used by migrations.

    Attributes:
        selectable_lexical_keys_dummy: A SelectableLexicalKey value.
        wiktionary_pos_tags_dummy: A source-entry WiktionaryPosTag value.
        wink_pos_tags_dummy: A contextual-token WinkPosTag value.

    This metadata table does not supply game moves or model input examples.
    """

    __tablename__ = "dummy_table"
    __table_args__ = (
        PrimaryKeyConstraint(
            "selectable_lexical_keys_dummy",
            "wiktionary_pos_tags_dummy",
            "wink_pos_tags_dummy",
            name="dummy_table_pkey",
        ),
        {"schema": "dictionary"},
    )

    selectable_lexical_keys_dummy: Mapped[SelectableLexicalKey] = mapped_column(
        Enum(
            SelectableLexicalKey,
            values_callable=lambda cls: [member.value for member in cls],
            name="selectable_lexical_key",
            schema="dictionary",
        ),
        primary_key=True,
    )
    wiktionary_pos_tags_dummy: Mapped[WiktionaryPosTag] = mapped_column(
        Enum(
            WiktionaryPosTag,
            values_callable=lambda cls: [member.value for member in cls],
            name="wiktionary_pos_tag",
            schema="dictionary",
        ),
        primary_key=True,
    )
    wink_pos_tags_dummy: Mapped[WinkPosTag] = mapped_column(
        Enum(
            WinkPosTag,
            values_callable=lambda cls: [member.value for member in cls],
            name="wink_pos_tag",
            schema="dictionary",
        ),
        primary_key=True,
    )


class Words(Base):
    """Keep lowercase vocabulary keys referenced by dependent tables.

    Attributes:
        word: Primary dictionary spelling, referenced by ml.embeddings.word. A key
            does not itself contain selected dictionary text or a numeric embedding.
    """

    __tablename__ = "words"
    __table_args__ = (
        CheckConstraint("word = lower(word)", name="lowercase_word"),
        PrimaryKeyConstraint("word", name="words_pkey"),
        {"schema": "dictionary"},
    )

    word: Mapped[str] = mapped_column(Text, primary_key=True)
