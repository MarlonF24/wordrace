/**
 * Ask for a hint from the player's current position.
 *
 * The browser sends the game ID. The server reads the latest word on each
 * side from this player's moves and the rules from the game. It sends those
 * words and rules to the search service without sharing the player's ID.
 */
import { isUuid } from '@/lib/database-id';
import { cookies } from 'next/headers';
import { NextRequest, NextResponse } from 'next/server';
import { requestDistance } from '@/lib/server/request-distance';
import { DATA_DB } from '@/lib/db';
import { SETTINGS } from '@/settings';

import { hintForDistance, type RouteHint } from '@/lib/route-hint';

/**
 * Return a route hint for the player identified by the browser cookie.
 *
 * The browser supplies a game ID. The server looks up both words and the rules.
 * Check that the player has joined that game, then read its saved words and
 * rules to build the search request. Return a distance category and move count.
 *
 * @param request - Request with a gameId query parameter and playerId cookie.
 * @returns A hint response. Return 400 for an invalid game ID, 401 for a missing or invalid cookie,
 * 404 for a game outside this player's history and 409 for missing starting words.
 * Completed lookups use HTTP 200, including No route and Offline results.
 */
export async function GET(request: NextRequest): Promise<NextResponse<RouteHint>> {
    // Reject a request without a game reference before reading player-specific data.
    const gameId = request.nextUrl.searchParams.get('gameId');
    if (!isUuid(gameId)) {
        return NextResponse.json({ category: 'Offline', steps: null }, { status: 400 });
    }

    // Use the cookie identity, not a caller-supplied player ID, to locate progress.
    const playerId = (await cookies()).get('playerId')?.value;
    if (!isUuid(playerId)) {
        return NextResponse.json({ category: 'Offline', steps: null }, { status: 401 });
    }

    // Require the player's membership and load the same rules used by gameplay.
    const link = await DATA_DB.getPlayerRace(gameId, playerId);
    const game = link?.game;

    if (!game) {
        return NextResponse.json({ category: 'Offline', steps: null }, { status: 404 });
    }

    // The target stays fixed in a regular game. In Collide the player can
    // move from both ends, so either word may have changed.
    const startStep = link.startLinks.at(-1);
    const targetStep = link.targetLinks.at(-1);
    if (!startStep || !targetStep) {
        return NextResponse.json({ category: 'Offline', steps: null }, { status: 409 });
    }

    // Use saved state so the hint follows the same word and field rules as the game.
    const position = { ...game, startWord: startStep.word, targetWord: targetStep.word };
    try {
        const result = await requestDistance(position, { verify: false, expectedGraphId: SETTINGS.dictionaryGraphId });
        return NextResponse.json(hintForDistance(result));
    } catch (error) {
        // A missing hint should not interrupt play or imply that the target is unreachable.
        console.error('Route search request failed:', error);
        return NextResponse.json({ category: 'Offline', steps: null });
    }
}
