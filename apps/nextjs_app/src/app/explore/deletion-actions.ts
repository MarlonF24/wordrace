'use server';

/** Apply deletion and Undo only to the player identified by the request cookie. */
import { revalidatePath } from 'next/cache';
import { getPlayerIdFromCookie } from '@/lib/server/player-cookie';
import { deleteSavedGame, undoSavedGameDeletion } from '@/lib/db/data/history-deletion';

/** Hide this player's saved game and refresh Explore.
 *
 * @param gameId - Game to hide for the player identified by the browser cookie.
 * @returns A receipt the browser can use to undo this deletion.
 * @throws Error if the player has no visible copy of this game.
 */
export async function deleteGameAction(gameId: string) {
    const receipt = await deleteSavedGame(gameId, await getPlayerIdFromCookie());
    revalidatePath('/explore', 'layout');
    return receipt;
}

/** Restore a saved game for the player identified by the cookie and refresh Explore.
 *
 * @param gameId - Game the player just deleted.
 * @param token - Token from the receipt returned by deleteGameAction.
 * @throws Error if the receipt expired, was already used or belongs to a different deletion.
 */
export async function undoGameDeletionAction(gameId: string, token: string) {
    await undoSavedGameDeletion(gameId, token, await getPlayerIdFromCookie());
    revalidatePath('/explore', 'layout');
}
