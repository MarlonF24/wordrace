/** Turn distance and proof metadata into the hint shown beside a player's current word. */
import type { DistanceResponse } from '@/api-clients/search_agent';

/** “No route” is proved absence. “Search incomplete” and “Offline” establish no distance. */
export type RouteHint =
    | { category: 'Hot' | 'Warm' | 'Cool' | 'Cold'; steps: number; exact?: boolean }
    | { category: 'No route' | 'Search incomplete' | 'Offline'; steps: null };

/** Label a validated distance response without receiving solver routes.
 *
 * @param result - Response checked by parseDistanceResponse, with proof status adjusted
 * by the caller if its graph does not match the playable dictionary.
 * @returns A distance category, or an explicit no-route/incomplete state. Zero moves is Hot.
 */
export function hintForDistance(result: DistanceResponse): RouteHint {
    if (result.status === 'unreachable') return { category: 'No route', steps: null };
    if (result.status === 'incomplete') return { category: 'Search incomplete', steps: null };
    const steps = result.distance;
    if (steps === null) return { category: 'Offline', steps: null };

    // The thresholds control presentation only; exactness comes from the solver's proof status.
    const category = steps <= 2 ? 'Hot' : steps <= 4 ? 'Warm' : steps <= 7 ? 'Cool' : 'Cold';
    return { category, steps, exact: result.status === 'exact' };
}
