/**
 * Start a race and save moves for the player who made them.
 *
 * The game stores the rules. Each player has a separate list of words
 * visited from each end of the race. A move adds one word to one list.
 * PostgreSQL uses the last word in each list to decide whether the player
 * has finished. See `gamePlayerLink` for the move count and elapsed time.
 */
import { metrics } from '@/lib/server/metrics';
import { isUuid } from '@/lib/database-id';
import { db } from './client';
import {
    playerTable,
    evaluationTable,
    racePositionTable,
    gameTable,
    gamePlayerLink,
    type RaceStep,
    getGameSettings,
    hasSelectedSection,
    type GameSettings,
} from './schema';
import { makeEnabledKeySet, type EnabledKeySet } from '@/lib/enabled-keys';
import type { GameMode } from '@/lib/game-modes';
import { challengeForGame, ensureEvaluation } from '@/lib/challenges';
import { isTokenInRecord } from '@/lib/legal-move';
import { DictionaryRecordError } from '../dictionary/errors';
import { eq, and, isNull, sql } from 'drizzle-orm';
import { cache } from 'react';
import { SETTINGS } from '@/settings';

import { getWordRecord, type RichToken } from '../dictionary';
import { tokenizeToRichText } from '@/lib/rich-text-tokenization';
import { WINK_POS_TAGS, type WinkPosTag } from '@/lib/part-of-speech';

const COLLIDE_FORBIDDEN_POS: ReadonlySet<WinkPosTag> = new Set(['ADP', 'AUX', 'CCONJ', 'DET', 'PART', 'PRON', 'SCONJ']);

// Store the allowed tags with the game so the buttons and hints use the same rules.
const AVAILABLE_POS_BY_MODE: Record<GameMode, EnabledKeySet<WinkPosTag>> = {
    regular: makeEnabledKeySet(WINK_POS_TAGS),
    collide: makeEnabledKeySet(WINK_POS_TAGS.filter((tag) => !COLLIDE_FORBIDDEN_POS.has(tag))),
};

/**
 * Read the first word of the submitted start or target and check that
 * the mode allows its part of speech. For example, Collide excludes pronouns.
 *
 * @param text - Start form input. Only the first item from the tokenizer is used.
 * @param label - Which input to identify if validation fails.
 * @param mode - Determines which parts of speech the game allows.
 * @returns The word as typed, its base form and its part of speech.
 * @throws Error if the first item is absent, plain text or a disallowed word.
 */
function readEndpoint(text: string, label: 'start' | 'target', mode: GameMode): RichToken {
    const token = tokenizeToRichText(text)[0];
    if (typeof token !== 'object') {
        throw new Error(`Enter a ${label} word without leading spaces or punctuation.`);
    }

    // Apply the same restrictions to the starting words as to later clicks.
    if (!AVAILABLE_POS_BY_MODE[mode][token.pos]) {
        throw new Error(
            `Choose a different ${label} word. This mode excludes words tagged ${token.pos}, including “${token.word}”.`
        );
    }
    return token;
}

/**
 * Choose the lowercase dictionary key for a starting word or a later click.
 * For example, “eats” leads to “eat” when the game uses lemmas.
 */
function wordForGame(token: RichToken, settings: GameSettings): string {
    return (settings.lemmatise ? token.lemma : token.word).toLowerCase();
}

/**
 * Register the ID from the browser cookie on the first visit.
 * Repeated or simultaneous requests leave the original creation time intact.
 *
 * @param playerId - UUID the proxy assigned to this browser.
 */
export async function ensurePlayerExists(playerId: string): Promise<void> {
    await db.insert(playerTable).values({ id: playerId }).onConflictDoNothing();
}

/**
 * Read one player's moves together with the rules for their game.
 *
 * @param gameId - Game requested in a page URL, hint or analysis request.
 * @param playerId - Player identified by the request cookie.
 * @returns The player's saved progress and game, or undefined for a malformed
 * ID, a game the player has never joined or one hidden during the Undo period.
 */
export async function getPlayerRace(gameId: string, playerId: string) {
    // Invalid text in a UUID comparison would make PostgreSQL reject the query.
    if (!isUuid(gameId) || !isUuid(playerId)) return undefined;
    return db.query.gamePlayerLink.findFirst({
        where: { gameId, playerId, deletedAt: { isNull: true } },
        with: { game: true },
    });
}

/**
 * Create a game and register its creator as the first player and administrator.
 * The game, membership and initial position are saved together with the shared
 * evaluation reference. A failed write leaves none of this new race behind.
 *
 * The game uses the first word of each input. With “Use lemmas” enabled,
 * “eats” becomes “eat”. If the player chose “eat” and “eats”, the two sides
 * would already match, so the server refuses to start that race.
 *
 * Both words must exist in the dictionary. The start needs a selected
 * section to play from. In Collide the target does too, because the player
 * can move from either word.
 *
 * @param playerId - Player who creates and joins the game.
 * @param gameData - The player's choices from the start form or an earlier game.
 * @returns The new game, including its ID and creation time.
 * @throws Error if either word fails these checks, the two words match,
 * the player selects no section or the database cannot save the race.
 */
export async function createGame(playerId: string, gameData: GameSettings) {
    // A replay can include the full previous game. Keep only the player's choices.
    const settings = getGameSettings(gameData);
    if (!hasSelectedSection(settings)) {
        throw new Error('Choose at least one dictionary section.');
    }

    // Check for a match after choosing the word forms. “eat” and “eats”
    // can otherwise start a race that has already finished.
    const startToken = readEndpoint(settings.startWord, 'start', settings.mode);
    const targetToken = readEndpoint(settings.targetWord, 'target', settings.mode);
    const startWord = wordForGame(startToken, settings);
    const targetWord = wordForGame(targetToken, settings);
    if (startWord === targetWord) throw new Error('Start and target words cannot be the same');

    // Check the same spellings that the race will save. For example, when
    // the player enters “eats”, the fixed target may actually be “eat”.
    const race = { ...settings, startWord, targetWord, availablePos: AVAILABLE_POS_BY_MODE[settings.mode] };
    await Promise.all([getWordRecordForGame(race, startWord), getWordRecordForGame(race, targetWord)]);

    // Keep dictionary reads outside the transaction. The new race, membership,
    // position and evaluation reference must commit together.
    const created = await db.transaction(async (transaction) => {
        // Games with the same words, rules and dictionary can reuse the same analysis.
        const evaluationId = await ensureEvaluation(transaction, challengeForGame(race));
        const [game] = await transaction
            .insert(gameTable)
            .values({
                evaluationId,
                ...race,
            })
            .returning();

        // Start both clocks together. In regular mode the target list keeps its
        // initial word, so the same completion check works for both modes.
        const timestamp = Date.now();
        await transaction.insert(gamePlayerLink).values({
            gameId: game.id,
            playerId,
            admin: true,
            startLinks: [{ word: startWord, timestamp }],
            targetLinks: [{ word: targetWord, timestamp }],
        });
        await transaction
            .insert(racePositionTable)
            .values({ gameId: game.id, playerId, startIndex: 0, targetIndex: 0, evaluationId });
        return game;
    });

    // A race starts once the game, membership and first position have all been saved.
    metrics.races.inc({ mode: created.mode, event: 'started' });
    return created;
}

/**
 * Load a word with only the dictionary fields selected for the game.
 *
 * Calls with the same game object and word share a result during one React
 * server request. This avoids repeat reads when both sides show the same word.
 *
 * @param game - Race settings with the target spelling already resolved.
 * @param word - Spelling to look up. If the game uses lemmas, pass “eat” for “eats”.
 * @param reader - Pass the move transaction while holding a row lock. Page
 * renders can omit this to use the dictionary client.
 * @returns The word record with unselected fields removed.
 * @throws DictionaryRecordError if the word is missing. A word with no
 * selected sections is allowed only as the fixed target of a Regular race.
 */
export const getWordRecordForGame = cache((game: GameSettings, word: string, reader?: Pick<typeof db, 'select'>) => {
    // Reaching the fixed target ends the race. Match the exact spelling
    // PostgreSQL uses to decide whether the two histories have met.
    const isFixedTarget = game.mode === 'regular' && word === game.targetWord;
    return getWordRecord(word, game, { requireSelectedSection: !isFixedTarget, reader });
});

/**
 * Check a clicked word and append it to the player's history on one side.
 *
 * The server chooses between the displayed spelling and the word's dictionary
 * form (lemma) using the saved game rules. Before saving the move, it checks
 * that the destination exists. Only the fixed target in Regular can lack
 * all selected sections.
 * The browser supplies the token. The server checks its spelling, lemma and
 * part of speech against the text this game allows the player to see.
 *
 * @param gameId - Game that supplies the rules for the move.
 * @param playerId - Player whose history is updated.
 * @param token - Clicked word with its displayed spelling, lemma, and part of speech.
 * @param side - End of the race to extend. Defaults to the start side.
 * @returns The loaded dictionary record, appended step, and completion state.
 * @throws Error if the game or membership is missing, the move tries to change
 * a fixed target, the part of speech is disabled or the dictionary lookup fails.
 */
export async function addRaceStep(
    gameId: string,
    playerId: string,
    token: RichToken,
    side: 'start' | 'target' = 'start'
) {
    // The browser supplies the game ID. Only a saved game can tell us its rules.
    if (!isUuid(gameId)) throw new Error('Game not found');
    const [saved] = await db
        .select({ game: gameTable, expectedGraphId: evaluationTable.expectedGraphId })
        .from(gameTable)
        .innerJoin(evaluationTable, eq(evaluationTable.id, gameTable.evaluationId))
        .where(eq(gameTable.id, gameId));
    if (!saved) throw new Error('Game not found');
    const { game, expectedGraphId } = saved;

    // Server actions receive values from the browser even when callers use TypeScript.
    if (side !== 'start' && side !== 'target') {
        throw new Error('Choose the start or target side of the race.');
    }

    // Regular games have a fixed target, even though both histories exist.
    if (side === 'target' && game.mode !== 'collide') {
        throw new Error('Only Collide games allow moves from the target word.');
    }

    // Lock this membership until the move is validated and saved. Two tabs must
    // validate against successive positions, not both against an outdated entry.
    const move = await db.transaction(async (transaction) => {
        const visiblePlayer = and(
            eq(gamePlayerLink.gameId, gameId),
            eq(gamePlayerLink.playerId, playerId),
            isNull(gamePlayerLink.deletedAt)
        );
        const [progress] = await transaction.select().from(gamePlayerLink).where(visiblePlayer).for('update');
        if (!progress) throw new DictionaryRecordError('You have not joined this game.');
        if (progress.found)
            throw new DictionaryRecordError('This race is already complete. Start another race to keep exploring.');

        // The saved entry supplies the real token. A valid destination alone does
        // not establish that the player could click it from this position.
        const historyColumn = side === 'start' ? 'startLinks' : 'targetLinks';
        const source = progress[historyColumn].at(-1);
        if (!source) throw new Error('The saved race has no current word.');

        // Reuse the connection holding the lock for both lookups. If every
        // move waited for a second connection, a full pool could never drain.
        const sourceRecord = await getWordRecordForGame(game, source.word, transaction);
        if (!token || !game.availablePos[token.pos] || !isTokenInRecord(sourceRecord, token)) {
            throw new DictionaryRecordError(
                'That word is not a legal link from your current entry. Reload the race and choose a highlighted word.'
            );
        }

        // Look up the destination before saving either the word or its position.
        const dictionaryWord = wordForGame(token, game);
        const record = await getWordRecordForGame(game, dictionaryWord, transaction);
        const newStep: RaceStep = { word: dictionaryWord, timestamp: Date.now() };

        // A game can survive a dictionary deployment. Keep its route available,
        // but do not certify a finish assembled under different dictionary versions.
        const sameDictionary = expectedGraphId === SETTINGS.dictionaryGraphId;

        // Both lanes share the membership lock and the database completion calculation.
        const [updated] = await transaction
            .update(gamePlayerLink)
            .set({
                [historyColumn]: sql`${gamePlayerLink[historyColumn]} || ${JSON.stringify([newStep])}::jsonb`,
                dictionaryUnchanged: progress.dictionaryUnchanged && sameDictionary,
            })
            .where(visiblePlayer)
            .returning();
        // Preserve the actual interleaving of Collide moves. Millisecond timestamps
        // alone cannot distinguish simultaneous moves made from different tabs.
        await transaction.insert(racePositionTable).values({
            gameId,
            playerId,
            startIndex: updated.startLinks.length - 1,
            targetIndex: updated.targetLinks.length - 1,
        });
        return { record, newStep, found: updated.found };
    });

    // The membership lock ensures that only one click can finish this race.
    if (move.found) metrics.races.inc({ mode: game.mode, event: 'finished' });
    return move;
}
