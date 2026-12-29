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
} from "../dictionary/types";
import { makeEnabledKeySet, type EnabledKeySet } from '@/lib/enabled-keys';
import { GAME_MODE_VALUES } from '@/lib/game-modes';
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
   * The word to reach in Normal or the starting word for the second side in Collide.
   * The database rejects a value equal to startWord.
   */
  targetWord: pgCore.text().notNull(),
  /**
   * In Normal, follow clicks from the start to a fixed target.
   * In Collide, move from either end until the two words match.
   */
  mode: gameMode().default("normal").notNull(),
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
 * actual values before inserting a new game.
 */
export function getGameSettings(input: GameSettings): GameSettings {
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
