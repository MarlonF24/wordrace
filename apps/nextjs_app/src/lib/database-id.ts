/** Check IDs from URLs, cookies and form submissions before querying a PostgreSQL UUID column. */

/** Accept the hyphenated UUID spelling used for games, players and Undo tokens.
 * This only checks the format. The database query still needs to check who owns the game.
 */
export function isUuid(value: unknown): value is string {
    return typeof value === 'string' && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value);
}
