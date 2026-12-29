/**
 * Ask for a hint from the player's current position.
 *
 * The browser sends the game ID. The server reads the latest word on each
 * side from this player's moves and the rules from the game. It sends those
 * words and rules to the search service without sharing the player's ID.
 */
import { cookies } from "next/headers";
import { NextRequest, NextResponse } from "next/server";
import {
    searchCollide,
    searchRegular,
    type SearchRequest,
} from "@/api-clients/search_agent";
import { DATA_DB } from "@/lib/db";
import { getEnabledKeys } from "@/lib/enabled-keys";
import { SETTINGS } from "@/settings";

import { hintForPaths, type RouteHint } from "@/lib/route-hint";
import type { GameMode } from "@/lib/game-modes";

/**
 * Ask the search service for one route or two paths that meet.
 * The service sends 404 when it cannot find a route. An interrupted request
 * or a response without usable data leaves the hint offline.
 */
async function searchRoute(mode: GameMode, payload: SearchRequest): Promise<RouteHint> {
    // Bound the service wait independently of its graph-search limits.
    const timeoutMs = SETTINGS.mlSearchTimeoutSeconds * 1_000;
    const signal = AbortSignal.timeout(timeoutMs);

    try {
        // Both endpoints use the same failure responses. Only Collide has a second path.
        const search = mode === "collide" ? searchCollide : searchRegular;
        const { response, data } = await search({ body: payload, signal });
        if (response?.status === 404) return { category: "No route", steps: null };
        if (!data) return { category: "Offline", steps: null };

        // A missing second path would make a Collide hint look shorter than it is.
        if (mode === "collide") {
            if (!("target_path" in data) || !Array.isArray(data.target_path)) {
                return { category: "Offline", steps: null };
            }
            return hintForPaths(data.start_path, data.target_path);
        }
        return hintForPaths(data.start_path);
    } catch (error) {
        // The player can keep playing even if the service times out.
        console.error("Route search request failed:", error);
        return { category: "Offline", steps: null };
    }
}

/**
 * Return a route hint for the player identified by the browser cookie.
 *
 * The browser supplies a gameId, not the route endpoints or search rules.
 * Check that the player has joined that game, then read its saved words and
 * rules to build the search request. Return a distance category and move count.
 *
 * @param request - Request with a gameId query parameter and playerId cookie.
 * @returns A hint response. Invalid requests use HTTP 400, 401, 404, or 409;
 * completed lookups use HTTP 200, including No route and Offline results.
 */
export async function GET(
    request: NextRequest
): Promise<NextResponse<RouteHint>> {
    // Reject a request without a game reference before reading player-specific data.
    const gameId = request.nextUrl.searchParams.get("gameId");
    if (!gameId) {
        return NextResponse.json(
            { category: "Offline", steps: null },
            { status: 400 }
        );
    }

    // Use the cookie identity, not a caller-supplied player ID, to locate progress.
    const playerId = (await cookies()).get("playerId")?.value;
    if (!playerId) {
        return NextResponse.json(
            { category: "Offline", steps: null },
            { status: 401 }
        );
    }

    // Require the player's membership and load the same rules used by gameplay.
    const link = await DATA_DB.getPlayerRace(gameId, playerId);
    const game = link?.game;

    if (!game) {
        return NextResponse.json(
            { category: "Offline", steps: null },
            { status: 404 }
        );
    }

    // The target stays fixed in a regular game. In Collide the player can
    // move from both ends, so either word may have changed.
    const startStep = link.startLinks.at(-1);
    const targetStep = link.targetLinks.at(-1);
    if (!startStep || !targetStep) {
        return NextResponse.json(
            { category: "Offline", steps: null },
            { status: 409 }
        );
    }

    // Use saved state so the hint follows the same word and field rules as the game.
    const payload: SearchRequest = {
        start: startStep.word,
        target: targetStep.word,
        constraints: {
            lemmatized: game.lemmatise,
            available_lexical_fields: getEnabledKeys(game.lexicalFields),
            available_pos: getEnabledKeys(game.availablePos),
        },
    };
    return NextResponse.json(await searchRoute(game.mode, payload));
}
