/**
 * Translate a player's saved game position into a route hint for the browser.
 * The browser supplies a game ID; endpoints and rule masks come from that player's
 * persisted histories. Search-service failures are distinguished from a valid
 * response reporting that no route was found.
 */
import { cookies } from "next/headers";
import { NextRequest, NextResponse } from "next/server";
import {
    searchCollide,
    searchRegular,
    type SearchRequest,
} from "@/api-clients/search_agent";
import { DATA_DB } from "@/lib/db";
import { setLikeToArray } from "@/lib/db/data";
import { SETTINGS } from "@/settings";

/**
 * Hot/Warm/Cool/Cold summarize a returned move count. No route means the search
 * returned 404; Offline means its result could not be obtained or interpreted.
 */
type RouteHintCategory = "Hot" | "Warm" | "Cool" | "Cold" | "No route" | "Offline";

/** UI response for one route lookup, including valid no-route/offline outcomes. */
type SearchDifficultyResponse = {
    /** Display status based on returned distance or the type of search failure. */
    category: RouteHintCategory;
    /**
     * Number of moves in the returned route, summed across collide lanes, or null
     * when no route/count is available. It is not guaranteed to be an exact shortest
     * distance when the configured search service uses bounded learned search.
     */
    steps: number | null;
};

/**
 * Keep three search-service outcomes distinct before creating the UI response.
 *
 * kind identifies the variant: reachable carries a returned route; no-route means
 * the service returned 404; offline means no usable response was available. steps
 * exists only for reachable and has the move-count meaning of SearchDifficultyResponse.steps.
 * GET maps these variants to distance categories or the two nonnumeric statuses.
 */
type RouteSearchOutcome =
    | { kind: "reachable"; steps: number }
    | { kind: "no-route" }
    | { kind: "offline" };

/**
 * Convert a route length into the distance category shown in the UI.
 *
 * @param steps - Number of moves in the returned route, summed across both sides
 * for a collide game. Initial words do not count as moves.
 * @returns The user-facing route difficulty category.
 */
function categoryForSteps(steps: number): RouteHintCategory {
    if (steps <= 2) return "Hot";
    if (steps <= 4) return "Warm";
    if (steps <= 7) return "Cool";
    return "Cold";
}



/**
 * Request a route for the selected game mode and classify the response.
 *
 * A search-service 404 means no route was found. Timeouts, connection failures,
 * and other responses without route data produce the UI's Offline state.
 *
 * @param mode - Current game mode.
 * @param payload - Search request derived from persisted game state.
 * @returns A reachable link count, a valid no-route outcome, or offline state.
 */
async function searchRoute(
    mode: "normal" | "collide",
    payload: SearchRequest
): Promise<RouteSearchOutcome> {
    // Bound the service wait independently of its graph-search limits.
    const timeoutMs = SETTINGS.mlSearchTimeoutSeconds * 1_000;
    const signal = AbortSignal.timeout(timeoutMs);

    try {
        if (mode === "collide") {
            const result = await searchCollide({ body: payload, signal });
            if (result.response?.status === 404) return { kind: "no-route" };
            if (!result.data) return { kind: "offline" };

            // Each path includes its initial word; subtract both to count moves.
            return {
                kind: "reachable",
                steps: result.data.start_path.length + result.data.target_path.length - 2,
            };
            
        } else {

            // Use the single-lane endpoint in normal mode; both endpoints come from saved state.
            const result = await searchRegular({ body: payload, signal });
            if (result.response?.status === 404) return { kind: "no-route" };
            if (!result.data) return { kind: "offline" };

            return {
                kind: "reachable",
                steps: result.data.start_path.length - 1,
            };
        }

    } catch (error) {
        console.error("Route search request failed:", error);
        return { kind: "offline" };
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
): Promise<NextResponse<SearchDifficultyResponse>> {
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
    const link = await DATA_DB.db.query.gamePlayerLink.findFirst({
        where: { gameId, playerId },
        with: { game: true },
    });

    const game = link?.game;
    
    if (!game) {
        return NextResponse.json(
            { category: "Offline", steps: null },
            { status: 404 }
        );
    }

    // Both histories need roots, including the fixed target history in normal mode.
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
            available_lexical_fields: setLikeToArray(game.lexicalFields),
            available_pos: setLikeToArray(game.availablePos),
        },
    };
    const outcome = await searchRoute(game.mode, payload);

    // Convert only a returned route into a numeric hint; preserve distinct failure states.
    if (outcome.kind === "reachable") {
        return NextResponse.json({
            category: categoryForSteps(outcome.steps),
            steps: outcome.steps,
        });
    }
    if (outcome.kind === "no-route") {
        return NextResponse.json({ category: "No route", steps: null });
    }
    return NextResponse.json({ category: "Offline", steps: null });
}
