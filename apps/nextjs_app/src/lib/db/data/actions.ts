'use server';

import * as service from './service';
import { isDictionaryRecordError, type RichToken } from '../dictionary';

/**
 * Serializable result returned to WordButton after a move attempt.
 *
 * success=true means the move was saved. success=false carries a public dictionary
 * lookup message in error; unexpected server failures remain thrown exceptions.
 */
export type AddRaceStepActionResult =
    | { success: true }
    | { success: false; error: string };

/**
 * Create the database row for an anonymous cookie identity.
 *
 * @param playerId - UUID already assigned to the browser's playerId cookie.
 * @returns The inserted player row. Existing identities should be loaded first.
 */
export const createPlayerAction = async (playerId: string) => {
    return service.createPlayer(playerId);
};

/**
 * Save a clicked word and return lookup failures as messages for the game UI.
 *
 * @param gameId - Game whose rules apply to the move.
 * @param playerId - Player whose history is extended.
 * @param token - Clicked word with its displayed form, base form, and part of speech.
 * @param side - End of the race to extend.
 * @returns Success after saving the move, or a message if the dictionary lookup fails.
 * Other failures are thrown so they reach the caller's error handler.
 */
export async function addRaceStepAction(
    gameId: string,
    playerId: string,
    token: RichToken,
    side: 'start' | 'target' = 'start'
): Promise<AddRaceStepActionResult> {
    try {
        await service.addRaceStep(gameId, playerId, token, side);
        return { success: true };
    } catch (error) {
        // Expected lookup failures cross the Server Action boundary as data so
        // Next.js does not replace their messages in production.
        if (isDictionaryRecordError(error)) {
            return { success: false, error: error.message };
        }
        throw error;
    }
}
