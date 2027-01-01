/** Explain saved search progress to players and share retry rules with the game history worker.
 * These functions describe the current result. The worker decides when to run the next search.
 */

import type { SearchStatus } from '@/api-clients/search_agent';
import { UNCONFIRMED_DICTIONARY } from './search-distance';

/** Maximum automatic claims per challenge, including requests that fail or are interrupted. */
export const EVALUATION_MAX_ATTEMPTS = 4;

/** Retrying the same graph and dictionary cannot resolve these failures. */
export const BLOCKED_EVALUATION_REASONS = [UNCONFIRMED_DICTIONARY];

/** Search supplies the route outcome. The worker also records whether a job
 * is waiting for its first answer or could not reach the service.
 */
export type EvaluationStatus = SearchStatus | 'pending' | 'offline';

/** Search progress read from an evaluation, or from a position awaiting its evaluation.
 * Null fields come from a position whose evaluation has not yet been attached.
 */
export interface EvaluationProgress {
    /** Stored outcome, such as pending, exact or route_found; null means not yet attached. */
    status: EvaluationStatus | null;
    /** Why search stopped or why its proof could not be accepted for this dictionary. */
    stopReason: string | null;
    /** Claims already made by workers; null is treated as zero for an unattached position. */
    attempts: number | null;
    /** Active worker claim's deadline. Null or omitted means no known claim. */
    leaseUntil?: Date | null;
}

/** Check whether another attempt could still establish the shortest distance.
 *
 * @param result - Stored outcome or an unattached position with null fields.
 * @returns True even after automatic retries stop, so the player can request another attempt.
 */
export function isEvaluationUnfinished(result: EvaluationProgress): boolean {
    return (
        result.status !== 'exact' &&
        result.status !== 'unreachable' &&
        !BLOCKED_EVALUATION_REASONS.includes(result.stopReason ?? '')
    );
}

/** Decide whether the review should keep checking for results.
 * The worker can still pick up a position with no job. It also needs time to
 * finish its last attempt because the attempt count increases before search starts.
 * This check cannot tell whether a worker is running.
 *
 * @param result - Stored outcome, attempt count and optional worker lease deadline.
 * @returns Whether automatic checks may still observe a new result.
 */
export function isEvaluationPending(result: EvaluationProgress): boolean {
    if (!isEvaluationUnfinished(result)) return false;

    // The last attempt can still succeed until this worker's reservation expires.
    const attemptsLeft = (result.attempts ?? 0) < EVALUATION_MAX_ATTEMPTS;
    const workerHasTime = (result.leaseUntil?.getTime() ?? 0) > Date.now();
    return attemptsLeft || workerHasTime;
}

/** Explain a missing or non-exact result on a private review.
 * @param result - The starting position's analysis.
 * Callers display an exact distance separately.
 * @returns Why the minimum is missing and, when known, whether another attempt could help.
 */
export function evaluationMessage(result: EvaluationProgress): string {
    // Configuration failures take precedence over a route that search happened to find.
    if (result.stopReason === UNCONFIRMED_DICTIONARY)
        return 'We could not confirm that search used the same dictionary as this game. Repeating analysis cannot confirm a match. The site operator can set the dictionary version for new games.';
    // Distinguish a proved absence of routes from interrupted searches and service failures.
    if (result.status === 'unreachable') return 'Search proved there is no route under these rules.';
    if (result.status === 'offline')
        return 'The search service could not complete this request. A retry may succeed when the service is available.';
    if (result.status === 'route_found')
        return 'Search found a route. We don’t yet know whether it’s the shortest one.';
    if (result.status === 'incomplete') return 'Search stopped without finding a route. A route may still exist.';
    return 'We’ve scheduled a search to find the fewest moves between the starting words. You can keep playing.';
}
