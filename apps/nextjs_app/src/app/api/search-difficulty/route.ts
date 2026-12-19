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

type RouteHintCategory = "Hot" | "Warm" | "Cool" | "Cold" | "No route" | "Offline";

type SearchDifficultyResponse = {
    category: RouteHintCategory;
    steps: number | null;
};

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
        }

        const result = await searchRegular({ body: payload, signal });
        if (result.response?.status === 404) return { kind: "no-route" };
        if (!result.data) return { kind: "offline" };

        return {
            kind: "reachable",
            steps: result.data.start_path.length - 1,
        };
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
    const gameId = request.nextUrl.searchParams.get("gameId");
    if (!gameId) {
        return NextResponse.json(
            { category: "Offline", steps: null },
            { status: 400 }
        );
    }

    const playerId = (await cookies()).get("playerId")?.value;
    if (!playerId) {
        return NextResponse.json(
            { category: "Offline", steps: null },
            { status: 401 }
        );
    }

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
