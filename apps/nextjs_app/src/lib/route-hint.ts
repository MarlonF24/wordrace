/** Translate a search result into the distance estimate shown beside a race. */

/**
 * A route length counts moves, excluding the initial word on each side.
 * A search can stop at a limit before finding the shortest possible route.
 * “No route” means it found none. “Offline” means no usable answer arrived.
 */
export type RouteHint =
    | { category: 'Hot' | 'Warm' | 'Cool' | 'Cold'; steps: number }
    | { category: 'No route' | 'Offline'; steps: null };

/**
 * Count the moves in a regular route or both paths of a Collide result.
 * Paths contain their initial words. Two paths of three and two words
 * therefore take (3 - 1) + (2 - 1) = 3 moves in total.
 */
export function hintForPaths(startPath: string[], targetPath?: string[]): RouteHint {
    // Even a zero-move route must include the initial word on each side.
    if (!Array.isArray(startPath) || !startPath.length || targetPath?.length === 0) {
        return { category: 'Offline', steps: null };
    }
    if (targetPath && startPath.at(-1) !== targetPath.at(-1)) {
        return { category: 'Offline', steps: null };
    }

    // A regular route has a single path. Both Collide paths end at the meeting word.
    const startMoves = startPath.length - 1;
    const targetMoves = targetPath ? targetPath.length - 1 : 0;
    const steps = startMoves + targetMoves;

    // Shorter routes get warmer labels.
    if (steps <= 2) return { category: 'Hot', steps };
    if (steps <= 4) return { category: 'Warm', steps };
    if (steps <= 7) return { category: 'Cool', steps };
    return { category: 'Cold', steps };
}
