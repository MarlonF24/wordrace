from typing import Optional
import datetime
import enum
import uuid

from sqlalchemy import BigInteger, Boolean, CheckConstraint, Computed, DateTime, Enum, ForeignKeyConstraint, Index, Integer, PrimaryKeyConstraint, Text, UniqueConstraint, Uuid, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass


class GameMode(str, enum.Enum):
    REGULAR = 'regular'
    COLLIDE = 'collide'


class ChallengeEvaluations(Base):
    __tablename__ = 'challenge_evaluations'
    __table_args__ = (
        CheckConstraint('distance IS NULL OR distance >= 0', name='evaluation_distance_nonnegative'),
        CheckConstraint("status = ANY (ARRAY['pending'::text, 'exact'::text, 'route_found'::text, 'unreachable'::text, 'incomplete'::text, 'offline'::text])", name='evaluation_status_valid'),
        PrimaryKeyConstraint('id', name='challenge_evaluations_pkey'),
        UniqueConstraint('expected_graph_id', 'definition', name='evaluation_challenge_unique'),
        Index('evaluation_jobs_index', 'next_attempt_at', postgresql_where="(status <> ALL (ARRAY['exact'::text, 'unreachable'::text]))"),
        {'schema': 'public'}
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, server_default=text('gen_random_uuid()'))
    definition: Mapped[dict] = mapped_column(JSONB, nullable=False)
    expected_graph_id: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'pending'::text"))
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text('0'))
    next_attempt_at: Mapped[datetime.datetime] = mapped_column(DateTime(True), nullable=False, server_default=text('now()'))
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(True), nullable=False, server_default=text('now()'))
    graph_id: Mapped[Optional[str]] = mapped_column(Text)
    distance: Mapped[Optional[int]] = mapped_column(Integer)
    stop_reason: Mapped[Optional[str]] = mapped_column(Text)
    lease_until: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime(True))
    evaluated_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime(True))

    games: Mapped[list['Games']] = relationship('Games', back_populates='evaluation')
    race_positions: Mapped[list['RacePositions']] = relationship('RacePositions', back_populates='evaluation')


class Players(Base):
    __tablename__ = 'players'
    __table_args__ = (
        PrimaryKeyConstraint('id', name='players_pkey'),
        {'schema': 'public'}
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, server_default=text('gen_random_uuid()'))
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(True), nullable=False, server_default=text('now()'))

    game_player_link: Mapped[list['GamePlayerLink']] = relationship('GamePlayerLink', back_populates='player')


class Games(Base):
    __tablename__ = 'games'
    __table_args__ = (
        CheckConstraint("lexical_fields <> '{}'::jsonb", name='at_least_one_lexical_field'),
        CheckConstraint('start_word <> target_word', name='unique_start_target'),
        ForeignKeyConstraint(['evaluation_id'], ['public.challenge_evaluations.id'], name='games_evaluation_id_challenge_evaluations_id_fkey'),
        PrimaryKeyConstraint('id', name='games_pkey'),
        Index('game_evaluation_index', 'evaluation_id'),
        {'schema': 'public'}
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, server_default=text('gen_random_uuid()'))
    start_word: Mapped[str] = mapped_column(Text, nullable=False)
    target_word: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[GameMode] = mapped_column(Enum(GameMode, values_callable=lambda cls: [member.value for member in cls], name='game_mode'), nullable=False, server_default=text("'regular'::game_mode"))
    lemmatise: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text('true'))
    ai_hints_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text('false'))
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(True), nullable=False, server_default=text('now()'))
    available_pos: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text('\'{"X": true, "ADJ": true, "ADP": true, "ADV": true, "AUX": true, "DET": true, "NUM": true, "SYM": true, "INTJ": true, "NOUN": true, "PART": true, "PRON": true, "VERB": true, "CCONJ": true, "PROPN": true, "PUNCT": true, "SCONJ": true, "SPACE": true}\'::jsonb'))
    exclusive_entry_lexical_fields: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    exclusive_sense_lexical_fields: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    shared_lexical_fields: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    entry_lexical_fields: Mapped[dict] = mapped_column(JSONB, Computed('((exclusive_entry_lexical_fields || exclusive_sense_lexical_fields) || shared_lexical_fields)', persisted=True), nullable=False)
    sense_lexical_fields: Mapped[dict] = mapped_column(JSONB, Computed('(exclusive_sense_lexical_fields || shared_lexical_fields)', persisted=True), nullable=False)
    lexical_fields: Mapped[dict] = mapped_column(JSONB, Computed('((exclusive_entry_lexical_fields || exclusive_sense_lexical_fields) || shared_lexical_fields)', persisted=True), nullable=False)
    evaluation_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)

    evaluation: Mapped['ChallengeEvaluations'] = relationship('ChallengeEvaluations', back_populates='games')
    game_player_link: Mapped[list['GamePlayerLink']] = relationship('GamePlayerLink', back_populates='game')


class GamePlayerLink(Base):
    __tablename__ = 'game_player_link'
    __table_args__ = (
        ForeignKeyConstraint(['game_id'], ['public.games.id'], name='game_player_link_game_id_games_id_fkey'),
        ForeignKeyConstraint(['player_id'], ['public.players.id'], name='game_player_link_player_id_players_id_fkey'),
        PrimaryKeyConstraint('game_id', 'player_id', name='game_player_link_pkey'),
        Index('player_history_index', 'player_id', 'game_id'),
        {'schema': 'public'}
    )

    game_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    player_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    admin: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text('false'))
    start_links: Mapped[dict] = mapped_column(JSONB, nullable=False)
    target_links: Mapped[dict] = mapped_column(JSONB, nullable=False)
    found: Mapped[bool] = mapped_column(Boolean, Computed("(((start_links -> '-1'::integer) ->> 'word'::text) = ((target_links -> '-1'::integer) ->> 'word'::text))", persisted=True), nullable=False)
    link_count: Mapped[int] = mapped_column(Integer, Computed('(((jsonb_array_length(start_links) - 1) + jsonb_array_length(target_links)) - 1)', persisted=True), nullable=False)
    duration_ms: Mapped[int] = mapped_column(BigInteger, Computed("GREATEST(((((start_links -> '-1'::integer) ->> 'timestamp'::text))::bigint - (((start_links -> 0) ->> 'timestamp'::text))::bigint), ((((target_links -> '-1'::integer) ->> 'timestamp'::text))::bigint - (((target_links -> 0) ->> 'timestamp'::text))::bigint))", persisted=True), nullable=False)
    dictionary_unchanged: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text('true'))
    deleted_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime(True))
    deletion_token: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid)

    game: Mapped['Games'] = relationship('Games', back_populates='game_player_link')
    player: Mapped['Players'] = relationship('Players', back_populates='game_player_link')
    race_positions: Mapped[list['RacePositions']] = relationship('RacePositions', back_populates='game_player_link')


class RacePositions(Base):
    __tablename__ = 'race_positions'
    __table_args__ = (
        CheckConstraint('start_index >= 0 AND target_index >= 0', name='position_indices_nonnegative'),
        ForeignKeyConstraint(['evaluation_id'], ['public.challenge_evaluations.id'], name='race_positions_evaluation_id_challenge_evaluations_id_fkey'),
        ForeignKeyConstraint(['game_id', 'player_id'], ['public.game_player_link.game_id', 'public.game_player_link.player_id'], name='race_positions_kiac359AWCjC_fkey'),
        PrimaryKeyConstraint('game_id', 'player_id', 'move_number', name='race_positions_pkey'),
        Index('unassigned_race_positions_index', 'game_id', 'player_id', postgresql_where='(evaluation_id IS NULL)'),
        {'schema': 'public'}
    )

    game_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    player_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    start_index: Mapped[int] = mapped_column(Integer, nullable=False)
    target_index: Mapped[int] = mapped_column(Integer, nullable=False)
    move_number: Mapped[int] = mapped_column(Integer, Computed('(start_index + target_index)', persisted=True), primary_key=True)
    evaluation_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid)

    evaluation: Mapped[Optional['ChallengeEvaluations']] = relationship('ChallengeEvaluations', back_populates='race_positions')
    game_player_link: Mapped['GamePlayerLink'] = relationship('GamePlayerLink', back_populates='race_positions')
