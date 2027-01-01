/** Ask the search service how many moves remain, without requesting a solution path. */
import { searchDistance, type DistanceResponse } from '@/api-clients/search_agent';
import type { ChallengeDefinition } from '@/lib/db/data/schema';
import { getEnabledKeys, selectedDictionarySections } from '@/lib/enabled-keys';
import { distanceForDictionary, parseDistanceResponse, UNCONFIRMED_DICTIONARY } from '@/lib/search-distance';
import { metrics } from './metrics';
import { SETTINGS } from '@/settings';

/**
 * Use the same word and section rules for live hints and saved race analysis.
 *
 * @param position - Current words and rules. In Collide either word may have changed.
 * @param options - Which search limits to use and which dictionary the result must match.
 * @param options.verify - Request the limits for background analysis when true.
 * @param options.expectedGraphId - Dictionary version to check before accepting a minimum.
 * @returns A move count or a reason search could not establish a distance.
 * @throws Error if the service times out, fails or sends an invalid result.
 */
export async function requestDistance(
    position: ChallengeDefinition,
    { verify, expectedGraphId }: { verify: boolean; expectedGraphId: string }
): Promise<DistanceResponse> {
    // Include timeouts, invalid responses and network errors in the same measurement.
    const stopTimer = metrics.searchDuration.startTimer();
    let outcome = 'error';
    try {
        // Background work can wait longer than a player looking at a hint.
        const timeoutSeconds = verify ? SETTINGS.verificationRequestTimeoutSeconds : SETTINGS.mlSearchTimeoutSeconds;
        const { data, error, response } = await searchDistance({
            body: {
                mode: position.mode,
                start: position.startWord,
                target: position.targetWord,
                verify,
                constraints: {
                    lemmatized: position.lemmatise,
                    available_lexical_fields: selectedDictionarySections(position),
                    available_pos: getEnabledKeys(position.availablePos),
                },
            },
            signal: AbortSignal.timeout(timeoutSeconds * 1_000),
        });
        if (!data) {
            const status = response ? ` (HTTP ${response.status})` : '';
            throw new Error(`Search request failed${status} at ${SETTINGS.searchAgentUrl}.`, { cause: error });
        }

        // Search checks the paths. The web app checks the answer and its dictionary version.
        const result = distanceForDictionary(parseDistanceResponse(data), expectedGraphId);
        outcome = result.stop_reason === UNCONFIRMED_DICTIONARY ? 'unconfirmed' : 'ok';
        return result;
    } finally {
        stopTimer({ outcome });
    }
}
