/** Give returning players access to their saved games by keeping their anonymous ID in a cookie. */
import { isUuid } from '@/lib/database-id';
import { NextResponse } from 'next/server';
import type { NextRequest } from 'next/server';
import { SETTINGS } from './settings';

/**
 * Set or refresh the browser's anonymous player identity on application pages.
 *
 * @param request - Incoming page request, potentially containing a playerId cookie.
 * @returns A passthrough response carrying the existing ID or a newly generated UUID.
 * The cookie is HTTP-only, valid throughout the site, and lasts the configured
 * number of days. Database player creation occurs later in RootLayout.
 */
export function proxy(request: NextRequest) {
    // A damaged cookie cannot identify a saved player. Issue a valid ID before the layout runs.
    const existingId = request.cookies.get('playerId')?.value;
    const playerId = isUuid(existingId) ? existingId : crypto.randomUUID();

    // Refresh the expiry on each visit so a returning player can keep their history.
    const maxAgeSeconds = SETTINGS.playerCookieMaxAgeDays * 24 * 60 * 60;

    const response = NextResponse.next();

    response.cookies.set('playerId', playerId, {
        path: '/',
        maxAge: maxAgeSeconds,
        httpOnly: true,
        sameSite: 'lax',
    });

    return response;
}

// Keep the player cookie on app pages without running proxy work for assets.
export const config = {
    matcher: ['/((?!api|_next/static|_next/image|favicon.ico).*)'],
};
