"use client";

import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { type RaceStep } from "@/lib/db/data";
import { type GameMode } from "@/lib/game-modes";

import type { RouteHint } from "@/lib/route-hint";

const CATEGORY_STYLES: Record<RouteHint["category"], string> = {
    Hot: "bg-red-500 text-white",
    Warm: "bg-orange-400 text-white",
    Cool: "bg-sky-300 text-sky-950",
    Cold: "bg-slate-700 text-white",
    "No route": "bg-background text-foreground",
    Offline: "bg-muted text-muted-foreground",
};

/**
 * Ask the web server to look up a hint from the player’s saved position.
 *
 * @param gameId - Active game ID used by the server route to load player state.
 * @param signal - Abort signal owned by the calling effect.
 * @returns A route hint, mapping non-OK responses to `Offline`.
 */
async function fetchRouteHint(gameId: string, signal: AbortSignal): Promise<RouteHint> {
    const response = await fetch(`/api/search-difficulty?gameId=${gameId}`, {
        cache: "no-store",
        signal,
    });

    if (!response.ok) {
        return { category: "Offline", steps: null };
    }

    return response.json() as Promise<RouteHint>;
}

/**
 * Show the route-search result for the current game state.
 *
 * @param gameId - Active game ID used by the internal API route.
 * @param startStep - Current start-lane step, included to refetch after moves.
 * @param targetStep - Current target-lane step, included to refetch after collide moves.
 * @param mode - Game mode used only for accessible status text.
 */
export function RouteHintPanel({
    gameId,
    startStep,
    targetStep,
    mode,
}: {
    gameId: string;
    startStep: RaceStep;
    targetStep: RaceStep;
    mode: GameMode;
}) {
    // Keep display loading state separate from a valid No route or Offline response.
    const [hint, setHint] = useState<RouteHint | null>(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        // Give this word-position request its own cancellation signal.
        const controller = new AbortController();

        // Keep genuine failures visible as Offline, but ignore requests canceled by cleanup.
        void fetchRouteHint(gameId, controller.signal)
            .then((routeHint) => setHint(routeHint))
            .catch((error) => {
                if (!controller.signal.aborted) {
                    console.error("Route hint fetch failed:", error);
                    setHint({ category: "Offline", steps: null });
                }
            })
            .finally(() => {
                if (!controller.signal.aborted) {
                    setLoading(false);
                }
            });

        // Cancel stale work when the words change or the panel unmounts.
        return () => controller.abort();
    }, [gameId, startStep.word, targetStep.word]);

    // Derive accessible display text without interpreting null as a zero-move route.
    const category = loading ? "Searching..." : hint?.category ?? "Offline";
    const detail = hint?.steps === null || hint?.steps === undefined
        ? mode === "collide" ? "collide search" : "route search"
        : `about ${hint.steps} links`;

    return (
        <div className="flex flex-col items-center gap-1 text-center">
            <span className="text-[10px] uppercase font-bold text-muted-foreground tracking-widest">Route Hint</span>
            <Badge className={loading ? "bg-muted text-muted-foreground" : CATEGORY_STYLES[hint?.category ?? "Offline"]}>
                {category}
            </Badge>
            <span className="text-[10px] text-muted-foreground font-mono uppercase">{detail}</span>
        </div>
    );
}
