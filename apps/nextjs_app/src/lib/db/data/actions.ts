'use server';

import { getPlayerIdFromCookie } from '@/lib/server/player-cookie';
import * as service from './service';
import { isDictionaryRecordError, type RichToken } from '../dictionary';

/**
 * Tell the word button whether the move was saved. A failed dictionary
 * lookup includes a message that the page can show to the player.
 */
export type AddRaceStepActionResult = { success: true } | { success: false; error: string };

/**
 * Save a move for the player identified by this request's cookie.
 * The button supplies the clicked word and which side to extend.
 *
 * @param gameId - Game whose rules apply to the move.
 * @param token - Clicked word with its displayed spelling, lemma, and part of speech.
 * @param side - End of the race to extend.
 * @returns Success after saving the move, or a message if the dictionary lookup fails.
 * Other failures are thrown so they reach the caller's error handler.
 */
export async function addRaceStepAction(
    gameId: string,
    token: RichToken,
    side: 'start' | 'target' = 'start'
): Promise<AddRaceStepActionResult> {
    const playerId = await getPlayerIdFromCookie();
    try {
        // Save the move and position together. The worker discovers completed
        // histories and attaches their analyses on its next turn.
        await service.addRaceStep(gameId, playerId, token, side);
        return { success: true };
    } catch (error) {
        // Next.js hides thrown errors in production. Return the message when
        // a player can recover by choosing a different word.
        if (isDictionaryRecordError(error)) {
            return { success: false, error: error.message };
        }
        throw error;
    }
}
