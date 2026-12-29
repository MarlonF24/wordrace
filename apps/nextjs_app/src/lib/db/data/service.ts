/**
 * Start a race and save moves for the player who made them.
 *
 * The game stores the rules. Each player has a separate list of words
 * visited from each end of the race. A move adds one word to one list.
 * PostgreSQL uses the last word in each list to decide whether the player
 * has finished. See `gamePlayerLink` for the move count and elapsed time.
 */
import { db } from './client';
import {
    playerTable,
    gameTable,
    gamePlayerLink,
    type RaceStep,
    getGameSettings,
    hasSelectedSection,
    type GameSettings,
} from './schema';
import { makeEnabledKeySet, type EnabledKeySet } from '@/lib/enabled-keys';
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

// Store the allowed tags with the game so the buttons and hints use the same rules.
const AVAILABLE_POS_BY_MODE: Record<GameMode, EnabledKeySet<WinkPosTag>> = {
    normal: makeEnabledKeySet(WINK_POS_TAGS),
    collide: makeEnabledKeySet(WINK_POS_TAGS.filter((tag) => !COLLIDE_FORBIDDEN_POS.has(tag))),
};

/**
 * Read the first word of the submitted start or target and check that
 * the mode allows its part of speech. For example, Collide excludes pronouns.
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
 * Choose the dictionary word for a starting word or a later click.
 * For example, “eats” leads to “eat” when the game uses lemmas.
 */
function wordForGame(token: RichToken, settings: GameSettings): string {
    return settings.lemmatise ? token.lemma : token.word;
}

/**
 * Register the ID from the browser cookie on the first visit.
 * Repeated or simultaneous requests leave the original creation time intact.
 */
export async function ensurePlayerExists(playerId: string): Promise<void> {
    await db.insert(playerTable).values({ id: playerId }).onConflictDoNothing();
}

/**
 * Read one player's moves together with the rules for their game.
 *
 * The page and the hint request both need the player's latest words.
 * Return undefined if this player has no record for the requested game.
 */
export async function getPlayerRace(gameId: string, playerId: string) {
    return db.query.gamePlayerLink.findFirst({
        where: { gameId, playerId },
        with: { game: true },
    });
}

/**
 * Create a game and register its creator as the first player and administrator.
 * Both records are saved together. If either insert fails, neither is kept.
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
    const race = { ...settings, startWord, targetWord };
    await Promise.all([getWordRecordForGame(race, startWord), getWordRecordForGame(race, targetWord)]);

    // Keep dictionary reads outside the transaction. Only the two writes must
    // succeed together so a failed registration cannot leave a game with no player.
    return db.transaction(async (transaction) => {
        const [game] = await transaction.insert(gameTable).values({
            ...race,
            availablePos: AVAILABLE_POS_BY_MODE[settings.mode],
        }).returning();

        // Start both clocks together. In normal mode the target list keeps its
        // initial word, so the same completion check works for both modes.
        const timestamp = Date.now();
        await transaction.insert(gamePlayerLink).values({
            gameId: game.id,
            playerId,
            admin: true,
            startLinks: [{ word: startWord, timestamp }],
            targetLinks: [{ word: targetWord, timestamp }],
        });
        return game;
    });
}

/**
 * Load a word with only the dictionary fields selected for the game.
 *
 * Calls with the same game object and word share a result during one React
 * server request. This avoids repeat reads when both sides show the same word.
 *
 * @param game - Race settings with the target spelling already resolved.
 * @param word - Spelling to look up. If the game uses lemmas, pass “eat” for “eats”.
 * @returns The word record with unselected fields removed.
 * @throws DictionaryRecordError if the word is missing. A word with no
 * selected sections is allowed only as the fixed target of a Normal race.
 */
export const getWordRecordForGame = cache((game: GameSettings, word: string) => {
    // Reaching the fixed target ends the race. Match the exact spelling
    // PostgreSQL uses to decide whether the two histories have met.
    const isFixedTarget = game.mode === 'normal' && word === game.targetWord;
    return getWordRecord(word, game, { requireSelectedSection: !isFixedTarget });
});

/**
 * Check a clicked word and append it to the player's history on one side.
 *
 * The server chooses between the displayed spelling and the word's dictionary
 * form (lemma) using the saved game rules. Before saving the move, it checks
 * that the destination exists. Only the fixed target in Normal can lack
 * all selected sections.
 * The browser supplies the token. The server does not check whether that
 * token appeared in the previous entry.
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
    // A click comes from the browser. Only the saved game determines which rules apply.
    const game = await db.query.gameTable.findFirst({
        where: {
            id: gameId,
        },
    });
    if (!game) {
        throw new Error('Game not found');
    }

    // Server actions receive values from the browser even when callers use TypeScript.
    if (side !== 'start' && side !== 'target') {
        throw new Error('Choose the start or target side of the race.');
    }

    // Normal games have a fixed target, even though both histories exist.
    if (side === 'target' && game.mode !== 'collide') {
        throw new Error('Only Collide games allow moves from the target word.');
    }

    // Apply the same part-of-speech restriction as the word buttons.
    if (!game.availablePos[token.pos]) {
        throw new Error(`POS "${token.pos}" is unavailable in this game`);
    }

    const dictionaryWord = wordForGame(token, game);

    // Check the destination before changing either history.
    const record = await getWordRecordForGame(game, dictionaryWord);

    // Save the time of this move alongside the word so the page can show each interval.
    const newStep: RaceStep = {
        word: dictionaryWord,
        timestamp: Date.now(),
    };

    // Append in PostgreSQL so two writes cannot replace each other's history.
    // The database recalculates the move count and completion status.
    const historyColumn = side === 'start' ? 'startLinks' : 'targetLinks';

    const [updatedPlayerGame] = await db
        .update(gamePlayerLink)
        .set({
            [historyColumn]: sql`${gamePlayerLink[historyColumn]} || ${JSON.stringify([newStep])}::jsonb`,
        })
        .where(and(eq(gamePlayerLink.gameId, gameId), eq(gamePlayerLink.playerId, playerId)))
        .returning();

    if (!updatedPlayerGame) throw new Error('The player has not joined this game.');
    return { record, newStep, found: updatedPlayerGame.found };
}
