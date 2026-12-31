'use client';

import { useEffect, useState } from 'react';
import { Badge } from '@/components/ui/badge';
import { type RaceStep } from '@/lib/db/data';
import { type GameMode } from '@/lib/game-modes';

import type { RouteHint } from '@/lib/route-hint';

const CATEGORY_STYLES: Record<RouteHint['category'], string> = {
    Hot: 'bg-red-500 text-white',
    Warm: 'bg-orange-400 text-white',
    Cool: 'bg-sky-300 text-sky-950',
    Cold: 'bg-slate-700 text-white',
    'No route': 'bg-background text-foreground',
    'Search incomplete': 'bg-muted text-muted-foreground',
    Offline: 'bg-muted text-muted-foreground',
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
        cache: 'no-store',
        signal,
    });

    if (!response.ok) {
        return { category: 'Offline', steps: null };
    }

    return response.json() as Promise<RouteHint>;
}

/**
 * Show an estimate of how many moves remain in this race.
 * When either word changes, request a new estimate. The server reads the
 * saved words itself, so the browser sends only the game ID.
 *
 * @param props - The race and the player's current position.
 * The caller keys this panel by game ID and both words so a new position starts
 * with fresh loading state rather than displaying a previous position's hint.
 *
 * @param props.gameId - Race to look up for this player.
 * @param props.startStep - Latest word reached from the start.
 * @param props.targetStep - Fixed target in Regular or latest word reached from the target in Collide.
 * @param props.mode - Which search to name when no distance is available.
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
    // While a request is in progress, show “Searching...” even if the
    // previous request ended with “No route” or “Offline”.
    const [hint, setHint] = useState<RouteHint | null>(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        // Give this word-position request its own cancellation signal.
        const controller = new AbortController();

        // Keep genuine failures visible as Offline, but ignore requests canceled by cleanup.
        void fetchRouteHint(gameId, controller.signal)
            .then((routeHint) => {
                if (!controller.signal.aborted) setHint(routeHint);
            })
            .catch((error) => {
                if (!controller.signal.aborted) {
                    console.error('Route hint fetch failed:', error);
                    setHint({ category: 'Offline', steps: null });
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

    // A missing estimate leaves room for the name of the search.
    // Zero is a real estimate when the two words already match.
    const category = loading ? 'Searching...' : (hint?.category ?? 'Offline');
    const detail =
        hint?.steps === null || hint?.steps === undefined
            ? mode === 'collide'
                ? 'collide search'
                : 'route search'
            : ` ${hint.exact ? 'Minimum' : 'About'} ${hint.steps} links`.trim();

    return (
        <div className="route-hint flex flex-col items-center gap-1 text-center">
            <span className="text-[10px] uppercase font-bold text-muted-foreground tracking-widest">Route Hint</span>
            <Badge
                className={loading ? 'bg-muted text-muted-foreground' : CATEGORY_STYLES[hint?.category ?? 'Offline']}
            >
                {category}
            </Badge>
            <span className="text-[10px] text-muted-foreground font-mono uppercase">{detail}</span>
        </div>
    );
}
