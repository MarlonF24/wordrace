'use server';

/** Save analysis requests for the cookie owner; the game history worker executes the searches. */
import { revalidatePath } from 'next/cache';
import { getPlayerIdFromCookie } from '@/lib/server/player-cookie';
import { getPlayerRace } from '@/lib/db/data/service';
import { queueRaceAnalysis, renewEvaluations } from '@/lib/db/data/evaluations';

/**
 * Save a request for the worker and refresh the player's review.
 *
 * @param gameId - Game in the current browser's history. A finished race
 * played under one dictionary version also qualifies for analysis of each move.
 * @returns Once missing jobs are queued and eligible retries renewed.
 * The worker may still be searching when the page refreshes.
 * @throws Error if the player cannot view the race or the database write fails.
 */
export async function requestAnalysis(gameId: string): Promise<void> {
    const race = await getPlayerRace(gameId, await getPlayerIdFromCookie());
    if (!race?.game) throw new Error('This race is not in your history.');

    // Queue missing positions before retrying jobs that exhausted their attempts.
    await queueRaceAnalysis(gameId, race.playerId);
    await renewEvaluations(gameId, race.playerId);
    revalidatePath(`/explore/race/${gameId}`);
}
