"""Map persisted public-schema game records for Python database access.

The web application defines the live-game schema in
apps/nextjs_app/src/lib/db/data/schema.ts. These ORM fields describe that stored
shape; the route-search HTTP API receives words and rules through SearchRequest
rather than loading the player's game here.
"""

from __future__ import annotations
import datetime
import enum
import uuid

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Enum,
    ForeignKeyConstraint,
    Integer,
    PrimaryKeyConstraint,
    Text,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """SQLAlchemy metadata base for public-schema game tables."""

    pass


class GameMode(str, enum.Enum):
    """normal extends one history toward a fixed target; collide extends both
    histories along outgoing links until their latest words match.
    """

    NORMAL = "normal"
    COLLIDE = "collide"


class Games(Base):
    """Store endpoints and rules shared by all players in one game.

    Attributes:
        id: Game UUID used by the web route and player membership records.
        start_word: Initial word for the start-side history.
        target_word: Fixed normal destination or initial word of the collide target
            lane.
        mode: NORMAL or COLLIDE, determining whether one or two histories are played.
        lemmatise: Use base-form token links when true, displayed-word links otherwise.
        created_at: Database timestamp when the game was inserted.
        exclusive_entry_lexical_fields: Enabled-key JSON set of entry-only sections.
        exclusive_sense_lexical_fields: Enabled-key JSON set of meaning-only sections.
        shared_lexical_fields: Enabled sections that can occur at both levels.
        entry_lexical_fields: Generated union of all three source sets, including
            sense-only fields; this matches the database expression as stored.
        sense_lexical_fields: Generated union of meaning-only and shared selections.
        lexical_fields: Generated union of every selected section, sent to route search.
        ai_hints_enabled: Whether the web game shows route-distance hints.
        available_pos: Enabled-key JSON set of contextual Wink token tags.
        game_player_link: ORM relationship to participating players' progress rows.
    """

    __tablename__ = "games"
    __table_args__ = (
        CheckConstraint(
            "lexical_fields <> '{}'::jsonb", name="at_least_one_lexical_field"
        ),
        CheckConstraint("start_word <> target_word", name="unique_start_target"),
        PrimaryKeyConstraint("id", name="games_pkey"),
        {"schema": "public"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, server_default=text("gen_random_uuid()")
    )
    start_word: Mapped[str] = mapped_column(Text, nullable=False)
    target_word: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[GameMode] = mapped_column(
        Enum(
            GameMode,
            values_callable=lambda cls: [member.value for member in cls],
            name="game_mode",
        ),
        nullable=False,
        server_default=text("'normal'::game_mode"),
    )
    lemmatise: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(True), nullable=False, server_default=text("now()")
    )
    exclusive_entry_lexical_fields: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    exclusive_sense_lexical_fields: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    shared_lexical_fields: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    entry_lexical_fields: Mapped[dict] = mapped_column(
        JSONB,
        Computed(
            "((exclusive_entry_lexical_fields || exclusive_sense_lexical_fields) || shared_lexical_fields)",
            persisted=True,
        ),
        nullable=False,
    )
    sense_lexical_fields: Mapped[dict] = mapped_column(
        JSONB,
        Computed(
            "(exclusive_sense_lexical_fields || shared_lexical_fields)", persisted=True
        ),
        nullable=False,
    )
    lexical_fields: Mapped[dict] = mapped_column(
        JSONB,
        Computed(
            "((exclusive_entry_lexical_fields || exclusive_sense_lexical_fields) || shared_lexical_fields)",
            persisted=True,
        ),
        nullable=False,
    )
    ai_hints_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    available_pos: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text(
            '\'{"X": true, "ADJ": true, "ADP": true, "ADV": true, "AUX": true, "DET": true, "NUM": true, "SYM": true, "INTJ": true, "NOUN": true, "PART": true, "PRON": true, "VERB": true, "CCONJ": true, "PROPN": true, "PUNCT": true, "SCONJ": true, "SPACE": true}\'::jsonb'
        ),
    )

    game_player_link: Mapped[list["GamePlayerLink"]] = relationship(
        "GamePlayerLink", back_populates="game"
    )


class Players(Base):
    """Store the anonymous browser player identity independently of game progress.

    Attributes:
        id: Player UUID shared with the web application's playerId cookie.
        created_at: Database timestamp when the identity was first inserted.
        game_player_link: ORM relationship to this player's game memberships.
    """

    __tablename__ = "players"
    __table_args__ = (
        PrimaryKeyConstraint("id", name="players_pkey"),
        {"schema": "public"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, server_default=text("gen_random_uuid()")
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(True), nullable=False, server_default=text("now()")
    )

    game_player_link: Mapped[list["GamePlayerLink"]] = relationship(
        "GamePlayerLink", back_populates="player"
    )


class GamePlayerLink(Base):
    """Store one player's ordered histories and derived completion statistics.

    Attributes:
        game_id: Game UUID; forms a composite primary key with player_id.
        player_id: Browser player's UUID.
        admin: Whether this player joined as the game's administrator.
        start_links: JSON array of word/timestamp steps from the initial start word.
        target_links: Corresponding array from the initial target word; normal mode
            leaves that lane at its root. Timestamps are Unix-epoch milliseconds.
        found: PostgreSQL-generated comparison of the two latest words.
        link_count: Total moves across both arrays, excluding their initial entries.
        duration_ms: Greater of each lane's latest-minus-initial timestamp differences,
            in milliseconds; not a continuously updated stopwatch.
        game: ORM relationship to the shared Games rules row.
        player: ORM relationship to the participating Players row.
    """

    __tablename__ = "game_player_link"
    __table_args__ = (
        ForeignKeyConstraint(
            ["game_id"],
            ["public.games.id"],
            name="game_player_link_game_id_games_id_fkey",
        ),
        ForeignKeyConstraint(
            ["player_id"],
            ["public.players.id"],
            name="game_player_link_player_id_players_id_fkey",
        ),
        PrimaryKeyConstraint("game_id", "player_id", name="game_player_link_pkey"),
        {"schema": "public"},
    )

    game_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    player_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    admin: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    start_links: Mapped[dict] = mapped_column(JSONB, nullable=False)
    target_links: Mapped[dict] = mapped_column(JSONB, nullable=False)
    found: Mapped[bool] = mapped_column(
        Boolean,
        Computed(
            "(((start_links -> '-1'::integer) ->> 'word'::text) = ((target_links -> '-1'::integer) ->> 'word'::text))",
            persisted=True,
        ),
        nullable=False,
    )
    link_count: Mapped[int] = mapped_column(
        Integer,
        Computed(
            "(((jsonb_array_length(start_links) - 1) + jsonb_array_length(target_links)) - 1)",
            persisted=True,
        ),
        nullable=False,
    )
    duration_ms: Mapped[int] = mapped_column(
        BigInteger,
        Computed(
            "GREATEST(((((start_links -> '-1'::integer) ->> 'timestamp'::text))::bigint - (((start_links -> 0) ->> 'timestamp'::text))::bigint), ((((target_links -> '-1'::integer) ->> 'timestamp'::text))::bigint - (((target_links -> 0) ->> 'timestamp'::text))::bigint))",
            persisted=True,
        ),
        nullable=False,
    )

    game: Mapped["Games"] = relationship("Games", back_populates="game_player_link")
    player: Mapped["Players"] = relationship(
        "Players", back_populates="game_player_link"
    )
