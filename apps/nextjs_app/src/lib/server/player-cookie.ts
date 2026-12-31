/** Identify the player when a server action or page needs access to saved games. */
import { isUuid } from '@/lib/database-id';
import { cookies } from 'next/headers';

/**
 * Read the anonymous player UUID from the current request's cookie.
 *
 * @returns The playerId cookie value assigned by proxy.ts. This helper neither
 * creates a cookie nor verifies that a player database row exists.
 * @throws Error when the cookie is missing or malformed. Routes excluded by the proxy must
 * handle cookie absence explicitly if they use player-specific state.
 */
export async function getPlayerIdFromCookie() {
    const cookieStore = await cookies();
    const playerId = cookieStore.get('playerId')?.value;

    if (!isUuid(playerId)) throw new Error('Missing or invalid player cookie. Reload the page and try again.');

    return playerId;
}
