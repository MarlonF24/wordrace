/**
 * Record who is playing each race, which rules apply and which words each
 * player has visited.
 *
 * A game stores the two initial words and the rules shared by its players. A row
 * in gamePlayerLink stores one player's progress in that game. Each list starts
 * with the word on that side. A move adds another word to the chosen list.
 * PostgreSQL calculates completion, move count, and elapsed time from those lists.
 */
import * as pgCore from "drizzle-orm/pg-core";
import { sql } from "drizzle-orm";
import {
  type SelectableExclusiveSenseLexicalKey,
  type SelectableExclusiveEntryLexicalKey,
  type SelectableSharedLexicalKey,
  type SelectableLexicalKey,
  SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
  SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
  SELECTABLE_SHARED_LEXICAL_KEYS,
} from "../dictionary/types";
import { makeEnabledKeySet, type EnabledKeySet } from '@/lib/enabled-keys';
import { DEFAULT_GAME_MODE, GAME_MODE_VALUES, isGameMode } from '@/lib/game-modes';
import type { EvaluationStatus } from '@/lib/evaluation-status';
import { type WinkPosTag, WINK_POS_TAGS } from "@/lib/part-of-speech";
import { SETTINGS } from '@/settings';

// Use a separate schema when this installation shares the database with another one.
const schemaName = SETTINGS.dataSchema;

export const schema = schemaName === 'public' ? undefined : pgCore.snakeCase.schema(schemaName);

const defineTable = (schema ? schema.table : pgCore.snakeCase.table) as pgCore.PgTableFn<string | undefined>;

/**
 * Players identified by the UUID stored in the browser's playerId cookie.
 * The same player can join several games. Each game they join gets a
 * separate row in gamePlayerLink.
 */
export const playerTable = defineTable("players", {
  /** Player UUID used by the cookie and gamePlayerLink.playerId. */
  id: pgCore.uuid().primaryKey().defaultRandom(),
  /** Database timestamp when this player identity was first inserted. */
  createdAt: pgCore.timestamp({withTimezone: true}).defaultNow().notNull(),
});

export const gameMode = pgCore.pgEnum("game_mode", GAME_MODE_VALUES);

// These choices determine which parts of an entry can appear during a race.
const dictionarySectionColumns = {
  /** Selected fields that appear only on entries, currently categories. */
  exclusiveEntryLexicalFields: pgCore.jsonb().$type<EnabledKeySet<SelectableExclusiveEntryLexicalKey>>().default({}).notNull(),
  /** Selected fields that appear only on meanings, such as glosses and examples. */
  exclusiveSenseLexicalFields: pgCore.jsonb().$type<EnabledKeySet<SelectableExclusiveSenseLexicalKey>>().default({}).notNull(),
  /** Selected fields that may appear on either entries or meanings, such as synonyms. */
  sharedLexicalFields: pgCore.jsonb().$type<EnabledKeySet<SelectableSharedLexicalKey>>().default({}).notNull(),
};

/**
 * Declare each choice a player can make here. The table, the start form's
 * TypeScript type and the settings copied by “Same Settings” use these columns.
 * Keep values assigned by the server or database on gameTable itself.
 */
const gameSettingColumns = {
  /** Word where the race begins. With “Use lemmas” enabled, “eats” is stored as “eat”. */
  startWord: pgCore.text().notNull(),
  /**
   * The word to reach in Regular or the starting word for the second side in Collide.
   * The database rejects a value equal to startWord.
   */
  targetWord: pgCore.text().notNull(),
  /**
   * In Regular, follow clicks from the start to a fixed target.
   * In Collide, move from either end until the two words match.
   */
  mode: gameMode().default(DEFAULT_GAME_MODE).notNull(),
  /**
   * When enabled, clicking “eats” opens the entry for “eat” (RichToken.lemma).
   * Otherwise the game looks up “eats” (RichToken.word). The same rule applies
   * to the two words entered on the start form.
   */
  lemmatise: pgCore.boolean().default(true).notNull(),
  /**
   * Show a hint after each move. Turning hints off hides the panel and
   * leaves the rules about which words can be clicked unchanged.
   */
  aiHintsEnabled: pgCore.boolean().default(false).notNull(),
  ...dictionarySectionColumns,
};

/**
 * Game setup shared by every participating player.
 *
 * Each game chooses which dictionary sections players can see. Definitions
 * belong to a meaning, categories belong to the whole entry, and synonyms
 * can occur on either. PostgreSQL combines these selections in lexicalFields
 * so route hints use the same sections that the player sees.
 */
export const gameTable = defineTable("games", {
  /** PostgreSQL assigns the ID used in the game URL when the insert leaves it out. */
  id: pgCore.uuid().primaryKey().defaultRandom().notNull(),
  ...gameSettingColumns,
  /** The game and its first recorded position share this evaluation. */
  evaluationId: pgCore.uuid().notNull().references((): pgCore.AnyPgColumn => evaluationTable.id),
  /** Database timestamp at game creation, independent of each player's join time. */
  createdAt: pgCore.timestamp({withTimezone: true}).defaultNow().notNull(),

  /**
   * The mode determines which words are clickable. Wink assigns a part of
   * speech to each occurrence of a word in the text. For example, “run”
   * can be a noun in “a run” and a verb in “I run”.
   */
  availablePos: pgCore.jsonb().$type<EnabledKeySet<WinkPosTag>>().default(makeEnabledKeySet(WINK_POS_TAGS)).notNull(),

  /**
   * Despite the name, PostgreSQL also includes sections found only on
   * individual meanings. This column contains the same keys as lexicalFields.
   */
  entryLexicalFields: pgCore.jsonb().generatedAlwaysAs(sql`(exclusive_entry_lexical_fields || exclusive_sense_lexical_fields || shared_lexical_fields)`).$type<EnabledKeySet<SelectableLexicalKey>>().notNull(),
  /**
   * PostgreSQL combines the sections that can appear on a single meaning.
   * For example, this can include definitions and synonyms but never categories.
   */
  senseLexicalFields: pgCore.jsonb().generatedAlwaysAs(sql`(exclusive_sense_lexical_fields || shared_lexical_fields)`).$type<EnabledKeySet<SelectableLexicalKey>>().notNull(),

  /**
   * PostgreSQL combines all selected sections here. Route search uses this
   * list to decide which links it can follow. The database rejects an empty list.
   */
  lexicalFields: pgCore.jsonb().generatedAlwaysAs(sql`(exclusive_entry_lexical_fields || exclusive_sense_lexical_fields || shared_lexical_fields)`).$type<EnabledKeySet<SelectableLexicalKey>>().notNull(),

}, (table) => [
  pgCore.index('game_evaluation_index').on(table.evaluationId),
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
 * One saved race, including its ID, creation time, player choices and rules.
 */
export type Game = typeof gameTable.$inferSelect;

/** Words and rules supplied by the player when starting or replaying a race. */
export type GameSettings = Pick<Game, keyof typeof gameSettingColumns>;

/** The player's selections for whole entries, individual meanings and sections shared by both. */
export type DictionarySections = Pick<Game, keyof typeof dictionarySectionColumns>;

/** Check that the game and search will agree on which sections are enabled.
 * Search lists the keys in each group, so even a key set to false would be included.
 *
 * @param sections - The three section groups from the start form or replay.
 * @throws Error if a group is missing or malformed, a key belongs to a different
 * group or an included key has any value other than true.
 */
export function validateDictionarySections(sections: DictionarySections): void {
  const allowedFields = {
    exclusiveEntryLexicalFields: SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
    exclusiveSenseLexicalFields: SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
    sharedLexicalFields: SELECTABLE_SHARED_LEXICAL_KEYS,
  };
  // Check each group independently. A real section name can still be in the wrong group.
  for (const group of Object.keys(allowedFields) as (keyof DictionarySections)[]) {
    const selection = sections[group];
    const allowed: readonly string[] = allowedFields[group];
    if (!selection || Array.isArray(selection) || typeof selection !== 'object'
      || Object.entries(selection).some(([field, enabled]) => !allowed.includes(field) || enabled !== true)) {
      throw new Error('Choose dictionary sections using the available checkboxes. Unselected sections must be omitted.');
    }
  }
}

/** A race needs at least one section to supply clickable text. */
export function hasSelectedSection(settings: DictionarySections): boolean {
  const groups = Object.keys(dictionarySectionColumns) as (keyof DictionarySections)[];
  return groups.some((group) => Object.keys(settings[group]).length > 0);
}

/**
 * Copy the player's choices from a form submission or a previous game.
 *
 * A saved game also has an ID, a creation time and calculated rules. TypeScript
 * allows that larger object wherever GameSettings is expected, so filter the
 * actual values before inserting a new game. Validate browser-supplied values
 * before using them to choose word forms or dictionary sections.
 *
 * @param input - Choices from a server action, optionally with extra saved-game fields.
 * @returns Validated player choices with server-assigned fields removed.
 * @throws Error if words, mode, boolean choices or dictionary section masks are malformed.
 */
export function getGameSettings(input: GameSettings): GameSettings {
  // PostgreSQL can coerce text booleans, while JavaScript treats "false" as true.
  // Reject such values before dictionary lookup and storage can disagree about the rules.
  if (
    !input || typeof input !== 'object' || Array.isArray(input)
    || typeof input.startWord !== 'string' || typeof input.targetWord !== 'string'
    || !isGameMode(input.mode)
    || typeof input.lemmatise !== 'boolean' || typeof input.aiHintsEnabled !== 'boolean'
  ) {
    throw new Error('Choose valid words, a game mode, word forms and route hint settings.');
  }
  validateDictionarySections(input);

  // Copy every declared player choice, excluding IDs, ownership and generated columns.
  const choices = Object.entries(input).filter(([name]) => Object.hasOwn(gameSettingColumns, name));
  return Object.fromEntries(choices) as GameSettings;
}

/** A word saved in one side's move history, including its initial word. */
export interface RaceStep {
  /**
   * Word the game opened. For example, clicking “eats” saves “eat” when
   * the game uses lemmas and “eats” otherwise.
   * The first step is the initial word and does not count as a move.
   */
  word: string;
  /** Time the word was saved, in milliseconds since the Unix epoch. */
  timestamp: number;
}

/**
 * One player's progress in one game, uniquely identified by gameId and playerId.
 * Both histories are initialized at join time, even when regular mode shows one lane.
 */
export const gamePlayerLink = defineTable("game_player_link", {
  /** Game whose endpoints and rules govern this player's race. */
  gameId: pgCore.uuid().references(() => gameTable.id).notNull(),
  /** Player whose progress is stored; refers to playerTable.id. */
  playerId: pgCore.uuid().references(() => playerTable.id).notNull(),
  /** A move under a different dictionary version makes this finish ineligible for records. */
  dictionaryUnchanged: pgCore.boolean().default(true).notNull(),
  /** When deletion was requested; hidden immediately, purged after the undo window. */
  deletedAt: pgCore.timestamp({ withTimezone: true }),
  /** Identifies this deletion so an older undo cannot restore a later deletion. */
  deletionToken: pgCore.uuid(),
  /** Whether this membership was created as the game's administrator. */
  admin: pgCore.boolean().default(false).notNull(),
  /** Ordered start-side {@link RaceStep} history, including its initial word at index zero. */
  startLinks: pgCore.jsonb().$type<RaceStep[]>().notNull(),
  /**
   * Ordered target-side history. Regular mode retains its fixed initial target;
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
  pgCore.index("player_history_index").on(table.playerId, table.gameId),
]);

/** Rules and endpoints that determine one search, independent of hint visibility. */
export type ChallengeDefinition = Omit<GameSettings, 'aiHintsEnabled'> & Pick<Game, 'availablePos'>;

/** Save one distance calculation that several games can share.
 * A worker reserves the row until leaseUntil while it asks search how many
 * moves remain. If the worker stops, another worker can retry after that time.
 * The web app stores the count and why search stopped. Routes stay with search.
 */
export const evaluationTable = defineTable('challenge_evaluations', {
  /** Games and positions keep this ID even if the spelling of a rule changes. */
  id: pgCore.uuid().primaryKey().defaultRandom(),
  definition: pgCore.jsonb().$type<ChallengeDefinition>().notNull(),
  /** Dictionary version declared when the challenge was saved; empty means unconfirmed. */
  expectedGraphId: pgCore.text().notNull(),
  /** Dictionary version used by search. For identical words the worker uses the saved version directly. */
  graphId: pgCore.text(),
  /** Only exact confirms a minimum. A route_found count may be longer than necessary. */
  status: pgCore.text().$type<EvaluationStatus>().default('pending').notNull(),
  /** Reported move count, not necessarily optimal. Null means search established no distance. */
  distance: pgCore.integer(),
  stopReason: pgCore.text(),
  /** Claims made so far, including interrupted requests. Explicit retries can reset this count. */
  attempts: pgCore.integer().default(0).notNull(),
  /** Earliest time to try again, even if a player requests analysis manually. */
  nextAttemptAt: pgCore.timestamp({ withTimezone: true }).defaultNow().notNull(),
  /** Another worker may reclaim the job after this time. Null means no worker holds it. */
  leaseUntil: pgCore.timestamp({ withTimezone: true }),
  createdAt: pgCore.timestamp({ withTimezone: true }).defaultNow().notNull(),
  evaluatedAt: pgCore.timestamp({ withTimezone: true }),
}, table => [
  // PostgreSQL compares JSON objects by their contents, regardless of key order.
  // Two players requesting the same search concurrently must share one job.
  pgCore.unique('evaluation_challenge_unique').on(table.expectedGraphId, table.definition),
  // Completed proofs never need another lease, so keep them out of the polling index.
  pgCore.index('evaluation_jobs_index').on(table.nextAttemptAt)
    .where(sql`${table.status} NOT IN ('exact', 'unreachable')`),
  pgCore.check('evaluation_distance_nonnegative', sql`${table.distance} IS NULL OR ${table.distance} >= 0`),
  pgCore.check('evaluation_status_valid', sql`${table.status} IN ('pending', 'exact', 'route_found', 'unreachable', 'incomplete', 'offline')`),
]);

/** Remember both current words after every click, including when two clicks
 * have the same timestamp. Each index counts moves from one side's starting
 * word. In Collide, two moves from the start and one from the target give
 * position (2, 1) after move 3. The starting position is (0, 0).
 */
export const racePositionTable = defineTable('race_positions', {
  gameId: pgCore.uuid().notNull(),
  playerId: pgCore.uuid().notNull(),
  /** Zero-based index of the last word reached in the start history at this position. */
  startIndex: pgCore.integer().notNull(),
  /** Zero-based index in the target history; always zero in Regular. */
  targetIndex: pgCore.integer().notNull(),
  moveNumber: pgCore.integer().generatedAlwaysAs(sql`start_index + target_index`).notNull(),
  /** The starting position shares the game’s evaluation. Later positions wait for the worker after a finish. */
  evaluationId: pgCore.uuid().references(() => evaluationTable.id),
}, table => [
  pgCore.primaryKey({ columns: [table.gameId, table.playerId, table.moveNumber] }),
  // The worker repeatedly looks for positions left unattached after completion.
  pgCore.index('unassigned_race_positions_index').on(table.gameId, table.playerId)
    .where(sql`${table.evaluationId} IS NULL`),
  pgCore.foreignKey({ columns: [table.gameId, table.playerId], foreignColumns: [gamePlayerLink.gameId, gamePlayerLink.playerId] }),
  pgCore.check('position_indices_nonnegative', sql`${table.startIndex} >= 0 AND ${table.targetIndex} >= 0`),
]);
