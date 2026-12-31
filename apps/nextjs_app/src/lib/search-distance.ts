/** Validate distance-only search responses before using them for hints or saved analysis. */
import type { DistanceResponse } from '@/api-clients/search_agent';

/** The saved game and search service could be using different dictionaries. */
export const UNCONFIRMED_DICTIONARY = 'dictionary_version_unconfirmed';

/**
 * Decide what a distance measured on the search graph tells us about this game.
 *
 * @param result - A checked response from /distance.
 * @param expectedGraphId - Version of the links in the playable dictionary.
 * An empty value means the installation has not confirmed a match.
 * @returns The original result for a match. Otherwise keep a route length as
 * an estimate and treat a missing route as inconclusive. The saved reason
 * tells the worker that retrying with the same configuration cannot help.
 */
export function distanceForDictionary(result: DistanceResponse, expectedGraphId: string): DistanceResponse {
    if (expectedGraphId && result.graph_id === expectedGraphId) return result;

    // A different graph can contain extra links or leave out playable ones.
    return {
        ...result,
        status: result.distance === null ? 'incomplete' : 'route_found',
        stop_reason: UNCONFIRMED_DICTIONARY,
    };
}

/** Read the search service's distance contract without accepting routes or unchecked JSON.
 *
 * @param value - Untrusted response body from the distance endpoint.
 * @returns Only distance, outcome, stopping reason and graph identity.
 * @throws Error if fields are missing, the distance is not a nonnegative safe integer,
 * or the outcome contradicts the presence of a distance. Exact and route_found
 * require a distance; incomplete and unreachable require null.
 */
export function parseDistanceResponse(value: unknown): DistanceResponse {
    if (
        typeof value !== 'object' ||
        value === null ||
        !('distance' in value) ||
        !('status' in value) ||
        !('stop_reason' in value) ||
        !('graph_id' in value)
    ) {
        throw new Error('Search returned an incomplete distance response.');
    }
    const { distance, status, stop_reason, graph_id } = value;

    // A numeric upper bound and a proved minimum are different outcomes, but both need a real move count.
    if (status !== 'exact' && status !== 'route_found' && status !== 'unreachable' && status !== 'incomplete') {
        throw new Error('Search returned an unknown distance outcome.');
    }
    if (typeof stop_reason !== 'string' || (graph_id !== null && typeof graph_id !== 'string')) {
        throw new Error('Search returned an invalid stopping reason or dictionary version.');
    }
    if (status === 'exact' || status === 'route_found') {
        if (typeof distance !== 'number' || !Number.isSafeInteger(distance) || distance < 0) {
            throw new Error('Search returned an invalid move count.');
        }
        return { distance, status, stop_reason, graph_id };
    }
    if (distance !== null) throw new Error('Search returned a distance without a route outcome.');
    return { distance, status, stop_reason, graph_id };
}
