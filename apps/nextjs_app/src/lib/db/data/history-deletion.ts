/** Delay removal of a player's saved game so the player can undo it.
 * A deleted game disappears from that player's history immediately. The game history worker
 * removes their moves only after the time to undo the deletion has passed.
 * Importing this module does not schedule cleanup. Call purgeDeletedGames to run it.
 */
import { and, eq, gt, inArray, isNull, lt, sql } from 'drizzle-orm';
import { isUuid } from '@/lib/database-id';
import { db } from './client';
import { gamePlayerLink, gameTable, racePositionTable } from './schema';
import { HISTORY_UNDO_MILLISECONDS, type HistoryDeletionReceipt } from '@/lib/history-deletion';

/** Hide one saved game while keeping its moves available for Undo.
 *
 * @param gameId - Game to remove from this player's history.
 * @param playerId - Player identified by the request cookie.
 * @returns A token for this deletion and the deadline in milliseconds since the Unix epoch.
 * @throws Error if the player has no visible copy of the game. A second request
 * cannot extend the original deadline.
 */
export async function deleteSavedGame(gameId: string, playerId: string): Promise<HistoryDeletionReceipt> {
    // IDs supplied to a server action may not come from the rendered button.
    if (!isUuid(gameId)) throw new Error('This game is no longer in your saved games.');
    const deletedAt = new Date();
    const token = crypto.randomUUID();
    // The owner check and state change must be one write; a repeated request cannot restart the timer.
    const [deleted] = await db
        .update(gamePlayerLink)
        .set({ deletedAt, deletionToken: token })
        .where(
            and(
                eq(gamePlayerLink.gameId, gameId),
                eq(gamePlayerLink.playerId, playerId),
                isNull(gamePlayerLink.deletedAt)
            )
        )
        .returning({ gameId: gamePlayerLink.gameId });
    if (!deleted) throw new Error('This game is no longer in your saved games.');
    return { gameId, token, expiresAt: deletedAt.getTime() + HISTORY_UNDO_MILLISECONDS };
}

/** Put a deleted game back in the player's history.
 *
 * @param gameId - Game named in the deletion receipt.
 * @param token - Token from the most recent deletion of this game by this player.
 * @param playerId - Player identified by the request cookie.
 * @throws Error if the token belongs to another deletion or player, the game
 * has already been restored or the deadline has passed.
 */
export async function undoSavedGameDeletion(gameId: string, token: string, playerId: string): Promise<void> {
    // Reject malformed receipts before comparing the two UUID columns.
    if (!isUuid(gameId) || !isUuid(token)) throw new Error('This Undo link is invalid.');

    // Require the current receipt and a live deadline in the same update that restores the membership.
    const [restored] = await db
        .update(gamePlayerLink)
        .set({ deletedAt: null, deletionToken: null })
        .where(
            and(
                eq(gamePlayerLink.gameId, gameId),
                eq(gamePlayerLink.playerId, playerId),
                eq(gamePlayerLink.deletionToken, token),
                gt(gamePlayerLink.deletedAt, new Date(Date.now() - HISTORY_UNDO_MILLISECONDS))
            )
        )
        .returning({ gameId: gamePlayerLink.gameId });
    if (!restored) throw new Error('The undo window has expired or this game has already been restored.');
}

/** Permanently remove up to twenty saved histories whose Undo period has ended.
 * Skip histories another worker has locked. Delete the game itself only after
 * the last player has lost their copy. Keep the shared search results.
 *
 * @param gameIds - Restrict cleanup to these games. An empty list skips cleanup.
 * Omit the list to consider all games.
 * @throws Database errors. Each removal commits separately, so earlier removals
 * still stand if a later one fails.
 */
export async function purgeDeletedGames(gameIds?: readonly string[]): Promise<void> {
    if (gameIds?.length === 0) return;

    // Bound each worker turn so a large deletion backlog cannot starve search evaluations.
    for (let count = 0; count < 20; count++) {
        const removed = await db.transaction(async (transaction) => {
            // Lock one expired membership so another worker cannot remove it at the same time.
            const [membership] = await transaction
                .select()
                .from(gamePlayerLink)
                .where(
                    and(
                        lt(gamePlayerLink.deletedAt, new Date(Date.now() - HISTORY_UNDO_MILLISECONDS)),
                        gameIds ? inArray(gamePlayerLink.gameId, [...gameIds]) : undefined
                    )
                )
                .limit(1)
                .for('update', { skipLocked: true });
            if (!membership) return false;

            // Serialize removals within a shared game. Otherwise two workers could each
            // see the other's membership and leave the game orphaned after both commit.
            await transaction
                .select({ id: gameTable.id })
                .from(gameTable)
                .where(eq(gameTable.id, membership.gameId))
                .for('update');

            // Remove this player's dependent positions before their histories.
            const owned = and(
                eq(gamePlayerLink.gameId, membership.gameId),
                eq(gamePlayerLink.playerId, membership.playerId)
            );
            await transaction
                .delete(racePositionTable)
                .where(
                    and(
                        eq(racePositionTable.gameId, membership.gameId),
                        eq(racePositionTable.playerId, membership.playerId)
                    )
                );
            await transaction.delete(gamePlayerLink).where(owned);

            // A shared game survives as long as any player still has a membership.
            await transaction
                .delete(gameTable)
                .where(
                    and(
                        eq(gameTable.id, membership.gameId),
                        sql`NOT EXISTS (SELECT 1 FROM ${gamePlayerLink} WHERE ${gamePlayerLink.gameId} = ${gameTable.id})`
                    )
                );
            return true;
        });
        if (!removed) break;
    }
}
