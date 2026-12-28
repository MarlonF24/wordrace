/**
 * Create game memberships and persist moves under the saved game rules.
 *
 * Game setup resolves initial word forms and enabled POS tags before insertion.
 * A move checks its token's POS and dictionary-field availability before appending
 * a RaceStep to the selected history. PostgreSQL derives completion and counters
 * from those histories; see gamePlayerLink in schema.ts for the stored fields.
 */
import { db } from './client';
import {
    playerTable,
    gameTable,
    gamePlayerLink,
    type RaceStep,
    type Game,
    type GameInsert,
    type EnabledKeySet,
} from './schema';
import type { GameMode } from '@/lib/game-modes';
import { eq, and, sql } from 'drizzle-orm';
import { cache } from 'react';

import { getWordRecord, type RichToken } from '../dictionary';
import { tokenizeToRichText } from '@/lib/rich-text-tokenization';
import { WINK_POS_TAGS, type WinkPosTag } from '@/lib/part-of-speech';

const COLLIDE_FORBIDDEN_POS: ReadonlySet<WinkPosTag> = new Set([
    'ADP',
    'AUX',
    'CCONJ',
    'DET',
    'PART',
    'PRON',
    'SCONJ',
]);

/**
 * Build the JSON-storable enabled-key object used by game.availablePos.
 *
 * @param tags - Recognized contextual Wink tags to enable.
 * @returns EnabledKeySet with each supplied tag mapped to true; unlisted tags are absent.
 */
function createEnabledPosSet(tags: readonly WinkPosTag[]): EnabledKeySet<WinkPosTag> {
    const result: EnabledKeySet<WinkPosTag> = {};
    for (const tag of tags) {
        result[tag] = true;
    }
    return result;
}

const AVAILABLE_POS_BY_MODE: Record<GameMode, EnabledKeySet<WinkPosTag>> = {
    normal: createEnabledPosSet(WINK_POS_TAGS),
    collide: createEnabledPosSet(WINK_POS_TAGS.filter((tag) => !COLLIDE_FORBIDDEN_POS.has(tag))),
};

/**
 * Reject endpoints whose contextual POS is disabled by this game's mode.
 *
 * @param mode - Mode name included in a rejected-endpoint message.
 * @param availablePos - Enabled-key set chosen for that mode.
 * @param startToken - First token parsed from the submitted start-word text.
 * @param targetToken - First token parsed from the submitted target-word text.
 * @throws Error identifying a start/target token with an unavailable POS.
 */
function assertAllowedEndpointTokens(
    mode: GameMode,
    availablePos: EnabledKeySet<WinkPosTag>,
    startToken: RichToken,
    targetToken: RichToken
): void {
    for (const [label, token] of [
        ['start', startToken],
        ['target', targetToken],
    ] as const) {
        if (!availablePos[token.pos]) {
            throw new Error(
                `${label} word "${token.word}" has unavailable POS "${token.pos}" for ${mode} mode`
            );
        }
    }
}

/**
 * Create a player row for the cookie identity assigned by `proxy.ts`.
 *
 * The caller supplies the UUID so the browser cookie and database row stay
 * aligned. Existing players are expected to be loaded before this is called.
 *
 * @param playerId - UUID stored in the browser's player cookie.
 * @returns The newly inserted player row.
 */
export async function createPlayer(playerId: string) {
    const [player] = await db
        .insert(playerTable)
        .values({
            id: playerId,
            createdAt: new Date(),
        })
        .returning();
    return player;
}

/**
 * Load one player's saved moves for a game.
 *
 * The row includes moves from both endpoints and whether their latest words match.
 * It does not include the game settings; page loaders request those separately.
 *
 * @param gameId - Game whose race state is requested.
 * @param playerId - Player whose race state is requested.
 * @returns The player's game row, or `undefined` if the player has not joined.
 */
export async function getGamePlayerLink(gameId: string, playerId: string) {
    return db.query.gamePlayerLink.findFirst({
        where: {
            gameId,
            playerId,
        },
    });
}

/**
 * Validate and create a game, then join the creating player as admin.
 *
 * Use the first token from each endpoint, optionally replacing it with its
 * dictionary base form (for example, "eats" becomes "eat"). Check that both
 * words have selected dictionary fields. Collide games also reject endpoint
 * words whose parts of speech are disabled.
 *
 * @param playerId - Player who creates and joins the game.
 * @param gameData - Game settings submitted by the start-game form.
 * @returns The persisted game after the creating player has joined it.
 * @throws Error when no dictionary section is selected, an endpoint is invalid,
 * both endpoints resolve to the same word, or a collide endpoint has a
 * restricted part of speech.
 */
export async function createGame(playerId: string, gameData: GameInsert) {
    // At least one section is needed to display dictionary text and expose moves.
    const selectedFieldCount =
        Object.keys(gameData.sharedLexicalFields ?? {}).length +
        Object.keys(gameData.exclusiveSenseLexicalFields ?? {}).length +
        Object.keys(gameData.exclusiveEntryLexicalFields ?? {}).length;
    if (selectedFieldCount === 0) {
        throw new Error('At least one lexical field must be selected to create a game');
    }

    // Derive allowed token tags from the mode before resolving either endpoint.
    const mode = gameData.mode ?? 'normal';
    const availablePos = AVAILABLE_POS_BY_MODE[mode];
    const startToken = tokenizeToRichText(gameData.startWord)[0];
    if (typeof startToken !== 'object') throw new Error('Could not tokenize start word');

    // Resolve the second endpoint with the same tokenizer and first-token convention.
    const targetToken = tokenizeToRichText(gameData.targetWord)[0];
    if (typeof targetToken !== 'object') throw new Error('Could not tokenize target word');

    // Choose displayed or base form once, so stored roots match later move rules.
    const insertStart = gameData.lemmatise ? startToken.lemma : startToken.word;
    const insertTarget = gameData.lemmatise ? targetToken.lemma : targetToken.word;

    // Prevent a race whose two chosen root forms already match.
    if (insertStart === insertTarget) {
        throw new Error('Start and target words cannot be the same');
    }

    // Both roots are persisted race steps and must satisfy the same click rule.
    assertAllowedEndpointTokens(mode, availablePos, startToken, targetToken);

    // Record loading validates word existence and selected-field availability before insertion.
    await Promise.all([
        getWordRecordForGame(gameData, insertStart),
        getWordRecordForGame(gameData, insertTarget),
    ]);

    // Persist the resolved endpoint forms and server-derived POS mask with the setup.
    const insert: GameInsert = {
        ...gameData,
        startWord: insertStart,
        targetWord: insertTarget,
        mode,
        availablePos,
    };

    const [game] = await db
        .insert(gameTable)
        .values(insert)
        .returning();

    // Initialize both histories for the creating player after the game row exists.
    await joinGame(playerId, game, true);

    return game;
}

/**
 * Add a player to a game and set the initial word for each end of the race.
 *
 * Normal mode shows only the start side, but both move histories are initialized
 * so the same saved game shape supports collide mode and completion checks.
 *
 * @param playerId - Player who joins the game.
 * @param game - Persisted game whose endpoints initialize the lane histories.
 * @param admin - Whether the player can administer the game.
 */
export async function joinGame(playerId: string, game: Game, admin: boolean = false) {
    // Use one join timestamp for both initial steps so lane durations share an origin.
    const time = Date.now();

    await db.insert(gamePlayerLink).values({
        gameId: game.id,
        playerId: playerId,
        admin: admin,
        startLinks: [{ word: game.startWord, timestamp: time }],
        targetLinks: [{ word: game.targetWord, timestamp: time }],
    });
}

/**
 * Load a word with only the dictionary fields selected for the game.
 *
 * Calls with the same game object and word share a result during one React
 * server request. This avoids repeat reads when both sides show the same word.
 *
 * @param game - Dictionary fields selected for this game.
 * @param word - Word to look up, already reduced to its base form if required.
 * @returns The word record with unselected fields removed.
 * @throws DictionaryRecordError if the word is missing or has no selected fields.
 */
export const getWordRecordForGame = cache(
    async (
        game: Pick<GameInsert, 'sharedLexicalFields' | 'exclusiveSenseLexicalFields' | 'exclusiveEntryLexicalFields'>,
        word: string
    ) => {
        return getWordRecord(
            word,
            game.sharedLexicalFields,
            game.exclusiveSenseLexicalFields,
            game.exclusiveEntryLexicalFields
        );
    }
);

/**
 * Check a clicked word and append it to the player's history on one side.
 *
 * The clicked word is looked up as typed or as its dictionary base form,
 * depending on the game setting. The lookup rejects missing words and words
 * without content in the selected dictionary sections before saving the move.
 *
 * @param gameId - Game that supplies the rules for the move.
 * @param playerId - Player whose history is updated.
 * @param token - Clicked word with its displayed form, base form, and part of speech.
 * @param side - End of the race to extend. Defaults to the start side.
 * @returns The loaded dictionary record, appended step, and completion state.
 */
export async function addRaceStep(
    gameId: string,
    playerId: string,
    token: RichToken,
    side: 'start' | 'target' = 'start'
) {
    // Read the persisted rules instead of accepting replacement settings from the click.
    const game = await db.query.gameTable.findFirst({
        where: {
            id: gameId,
        },
    });
    if (!game) {
        throw new Error('Game not found');
    }

    // Apply the same contextual POS restriction enforced by the word-button renderer.
    if (!game.availablePos[token.pos]) {
        throw new Error(`POS "${token.pos}" is unavailable in this game`);
    }

    const dictionaryWord = game.lemmatise ? token.lemma : token.word;

    // Loading the record validates the clicked token before appending history.
    const record = await getWordRecordForGame(game, dictionaryWord);

    // Timestamp the validated destination before appending it to its selected lane.
    const newStep: RaceStep = {
        word: dictionaryWord,
        timestamp: Date.now(),
    };

    // Choose one JSON history column; the database derives completion and counters from it.
    const historyColumn = side === 'start' ? 'startLinks' : 'targetLinks';

    const [updatedPlayerGame] = await db
        .update(gamePlayerLink)
        .set({
            [historyColumn]: sql`${gamePlayerLink[historyColumn]} || ${JSON.stringify([newStep])}::jsonb`,
        })
        .where(and(eq(gamePlayerLink.gameId, gameId), eq(gamePlayerLink.playerId, playerId)))
        .returning();

    return { record, newStep, found: updatedPlayerGame.found };
}
