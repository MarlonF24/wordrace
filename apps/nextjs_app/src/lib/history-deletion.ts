/** Time allowed to undo a saved-game deletion, in milliseconds from the server's request time.
 * The UI countdown, database deadline and worker cleanup use this same duration.
 */
export const HISTORY_UNDO_MILLISECONDS = 15_000;

/** The browser sends this receipt with the player's cookie to undo one deletion. */
export interface HistoryDeletionReceipt {
    /** Game hidden from this player's history. */
    gameId: string;
    /** The server checks this token and the player cookie before restoring the game. */
    token: string;
    /** Server deadline in milliseconds since the Unix epoch. */
    expiresAt: number;
}
