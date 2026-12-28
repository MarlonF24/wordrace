/**
 * Define persisted players, game rules, and each player's move histories.
 *
 * A game stores the two initial words and the rules shared by its players. A row
 * in gamePlayerLink stores one player's progress in that game. The two histories
 * always start with their initial words; a move is an additional history entry.
 * PostgreSQL calculates completion, move count, and elapsed time from those lists.
 */
import * as pgCore from "drizzle-orm/pg-core";
import { sql } from "drizzle-orm";
import {
  type SelectableExclusiveSenseLexicalKey,
  type SelectableExclusiveEntryLexicalKey,
  type SelectableSharedLexicalKey,
  type SelectableLexicalKey,
} from "../dictionary/types";
import { GAME_MODE_VALUES } from '@/lib/game-modes';
import { type WinkPosTag, WINK_POS_TAGS } from "@/lib/part-of-speech";
import { SETTINGS } from '@/settings';

// Live game data can live in `public` or in a configured schema for isolated environments.
const schemaName = SETTINGS.dataSchema;

export const schema = schemaName === 'public' ? undefined : pgCore.snakeCase.schema(schemaName);

const defineTable = schema
    ? pgCore.snakeCase.schema(schemaName).table
    : (pgCore.snakeCase.table as pgCore.PgTableFn<string | undefined>);

/**
 * Players identified by the UUID stored in the browser's playerId cookie.
 * This identity is shared across games; it is not a game membership by itself.
 */
export const playerTable = defineTable("players", {
  /** Player UUID used by the cookie and gamePlayerLink.playerId. */
  id: pgCore.uuid().primaryKey().defaultRandom(),
  /** Database timestamp when this player identity was first inserted. */
  createdAt: pgCore.timestamp({withTimezone: true}).defaultNow().notNull(),
});

export const gameMode = pgCore.pgEnum("game_mode", GAME_MODE_VALUES);

// Store a selected value as an object key with value true; omit unselected keys.
/**
 * A JSON-storable set: a selected string is an object key with value true;
 * unselected strings are absent. For example, {glosses: true} selects definitions.
 * Do not store false values: getEnabledKeys reads keys rather than filtering values.
 */
export type EnabledKeySet<T extends string> = Partial<Record<T, true>>;

/**
 * Return the enabled keys of a EnabledKeySet object as an array for API requests.
 *
 * @param selection - Object whose present keys all have value true; see {@link EnabledKeySet}.
 * @returns The present string keys. No sorting or value-based filtering is applied.
 */
export function getEnabledKeys<T extends string>(selection: EnabledKeySet<T>): T[] {
  return Object.keys(selection) as T[];
}

// Games store immutable setup plus generated lexical-field unions for querying records.
/**
 * Game setup shared by every participating player.
 *
 * The supplied lexical-field sets define which dictionary text is shown and which
 * links the search service can follow. Generated unions are calculated by
 * PostgreSQL; callers insert the three source sets rather than those derived fields.
 */
export const gameTable = defineTable("games", {
  /** UUID used in the /game/[gameId] URL and membership rows. */
  id: pgCore.uuid().primaryKey().defaultRandom().notNull(),
  /** Initial word for the start history, after createGame applies its endpoint rules. */
  startWord: pgCore.text().notNull(),
  /**
   * Destination in normal mode, or initial word of the second history in collide mode.
   * The database rejects a value equal to startWord.
   */
  targetWord: pgCore.text().notNull(),
  /**
   * normal extends the start history toward the fixed target; collide allows
   * both histories to extend along outgoing links until their latest words match.
   */
  mode: gameMode().default("normal").notNull(),
  /**
   * Use RichToken.lemma (base form, such as eat) for endpoints and moves when true;
   * use RichToken.word (displayed form, such as eats) otherwise.
   */
  lemmatise: pgCore.boolean().default(true).notNull(), // whether to use each word's lemma for dictionary lookups and route search
  /**
   * Show route-distance hints after moves. This controls the UI display; the
   * hint API builds its search rules from the other persisted game fields.
   */
  aiHintsEnabled: pgCore.boolean().default(false).notNull(), // whether to show route-distance hints after moves
  /** Database timestamp at game creation, independent of each player's join time. */
  createdAt: pgCore.timestamp({withTimezone: true}).defaultNow().notNull(),

  /**
   * Enabled Wink tags of clicked words in surrounding text. createGame derives
   * this set from the mode; it is not the part of speech of the destination entry.
   */
  availablePos: pgCore.jsonb().$type<EnabledKeySet<WinkPosTag>>().default(Object.fromEntries(WINK_POS_TAGS.map((v) => [v, true]))).notNull(),

  /** Selected fields that appear only on entries, currently categories. */
  exclusiveEntryLexicalFields: pgCore.jsonb().$type<EnabledKeySet<SelectableExclusiveEntryLexicalKey>>().default({}).notNull(),
  /** Selected fields that appear only on meanings, such as glosses and examples. */
  exclusiveSenseLexicalFields: pgCore.jsonb().$type<EnabledKeySet<SelectableExclusiveSenseLexicalKey>>().default({}).notNull(),
  /** Selected fields that may appear on either entries or meanings, such as synonyms. */
  sharedLexicalFields: pgCore.jsonb().$type<EnabledKeySet<SelectableSharedLexicalKey>>().default({}).notNull(),

  /**
   * Database-generated union of all three selected field sets. It contains the
   * same keys as lexicalFields; its stored expression also includes sense-only keys.
   */
  entryLexicalFields: pgCore.jsonb().generatedAlwaysAs(sql`(exclusive_entry_lexical_fields || exclusive_sense_lexical_fields || shared_lexical_fields)`).$type<EnabledKeySet<SelectableLexicalKey>>().notNull(),
  /**
   * Database-generated union of sense-only and shared selections, omitting
   * entry-only sections such as categories.
   */
  senseLexicalFields: pgCore.jsonb().generatedAlwaysAs(sql`(exclusive_sense_lexical_fields || shared_lexical_fields)`).$type<EnabledKeySet<SelectableLexicalKey>>().notNull(),
  
  /**
   * Database-generated union of every selected field, sent to route search.
   * At least one field must be selected according to the database check.
   */
  lexicalFields: pgCore.jsonb().generatedAlwaysAs(sql`(exclusive_entry_lexical_fields || exclusive_sense_lexical_fields || shared_lexical_fields)`).$type<EnabledKeySet<SelectableLexicalKey>>().notNull(),

}, (table) => [
  pgCore.check(
    "unique_start_target", 
    sql`${table.startWord} <> ${table.targetWord}`
  ),
  pgCore.check(
    "at_least_one_lexical_field", 
    sql`${table.lexicalFields} <> '{}'::jsonb`
  ),
]);

/**
 * Selected database row for gameTable, including PostgreSQL-generated unions.
 * Use GameInsert when supplying setup values for a new game.
 */
export type Game = typeof gameTable.$inferSelect;
/**
 * Values accepted when creating a game. Database defaults may be omitted;
 * generated columns are derived from the source rule sets rather than supplied.
 */
export type GameInsert = typeof gameTable.$inferInsert;

/** A word saved in one side's move history, including its initial word. */
export interface RaceStep {
  /**
   * Word reached in this history, using the game's chosen displayed/base form.
   * The first step is the initial word and does not count as a move.
   */
  word: string;
  /** Time the word was saved, in milliseconds since the Unix epoch. */
  timestamp: number;
}

// Each player has two ordered move histories. Their first words are the game
// endpoints; matching latest words completes the race. Initial words do not
// count as moves when PostgreSQL calculates linkCount.
/**
 * One player's progress in one game, uniquely identified by gameId and playerId.
 * Both histories are initialized at join time, even when normal mode shows one lane.
 */
export const gamePlayerLink = defineTable("game_player_link", {
  /** Game whose endpoints and rules govern this player's race. */
  gameId: pgCore.uuid().references(() => gameTable.id).notNull(),
  /** Player whose progress is stored; refers to playerTable.id. */
  playerId: pgCore.uuid().references(() => playerTable.id).notNull(),
  /** Whether this membership was created as the game's administrator. */
  admin: pgCore.boolean().default(false).notNull(),
  /** Ordered start-side {@link RaceStep} history, including its initial word at index zero. */
  startLinks: pgCore.jsonb().$type<RaceStep[]>().notNull(),
  /**
   * Ordered target-side history. Normal mode retains its fixed initial target;
   * collide mode extends it along outgoing dictionary links.
   */
  targetLinks: pgCore.jsonb().$type<RaceStep[]>().notNull(),
  /** Database-generated true value when the two histories' latest words match. */
  found: pgCore.boolean().generatedAlwaysAs(sql`(start_links -> -1 ->> 'word') = (target_links -> -1 ->> 'word')`).notNull(),
  /**
   * Total moves across both histories: their combined lengths minus the two
   * initial entries. A start history of four words and one target word counts as 3.
   */
  linkCount: pgCore.integer().generatedAlwaysAs(sql`jsonb_array_length(start_links) - 1 + jsonb_array_length(target_links) - 1`).notNull(),
  /**
   * Elapsed milliseconds from the initial step to the latest step of whichever
   * history has progressed for longer. It is not time elapsed since the last page load.
   */
  durationMs: pgCore.bigint("duration_ms", { mode: "number" }).generatedAlwaysAs(sql`
    greatest(
      (start_links -> -1 ->> 'timestamp')::bigint - (start_links -> 0 ->> 'timestamp')::bigint,
      (target_links -> -1 ->> 'timestamp')::bigint - (target_links -> 0 ->> 'timestamp')::bigint
    )
  `).notNull(),

}, (table) => [
  pgCore.primaryKey({columns: [table.gameId, table.playerId]}),
]);
