/**
 * Save the number of moves remaining at each position in a race.
 *
 * Starting a race creates the first job. After a finish, the game history
 * worker attaches jobs to the other positions. A job can serve many games
 * with the same words, rules and dictionary. The search API calculates the distances.
 */
import { and, count, eq, gte, lt, lte, or, isNull, inArray, notInArray, sql } from 'drizzle-orm';
import { EVALUATION_LEASE_MS, SETTINGS } from '@/settings';
import { challengeForGame, ensureEvaluation } from '@/lib/challenges';
import { EVALUATION_MAX_ATTEMPTS, BLOCKED_EVALUATION_REASONS } from '@/lib/evaluation-status';
import { requestDistance } from '@/lib/server/request-distance';
import { db } from './client';
import { getPlayerRace } from './service';
import { evaluationTable, racePositionTable, gamePlayerLink } from './schema';

/** Decide when a worker can take a job or a player can request another round of retries.
 *
 * @param now - Time at which to check the existing reservation and the retry delay.
 * @returns A SQL condition that also excludes confirmed answers and dictionary mismatches.
 */
function eligibleAt(now: Date) {
    return and(
        lte(evaluationTable.nextAttemptAt, now),
        or(isNull(evaluationTable.leaseUntil), lte(evaluationTable.leaseUntil, now)),
        or(isNull(evaluationTable.stopReason), notInArray(evaluationTable.stopReason, BLOCKED_EVALUATION_REASONS)),
        sql`${evaluationTable.status} NOT IN ('exact', 'unreachable')`
    );
}

/** Only jobs with attempts left can run without a player requesting another round. */
function readyForWorker(now: Date) {
    return and(eligibleAt(now), lt(evaluationTable.attempts, EVALUATION_MAX_ATTEMPTS));
}

/** Count positions the worker could claim now. Exclude active leases and jobs waiting to retry. */
export async function countReadyEvaluations(): Promise<number> {
    const [row] = await db.select({ jobs: count() }).from(evaluationTable).where(readyForWorker(new Date()));
    return row.jobs;
}

/**
 * Give unfinished jobs another round of attempts when a player requests analysis.
 *
 * @param gameId - Game whose positions include the initial word pair.
 * @param playerId - Player whose moves identify the remaining positions.
 * @returns Once eligible jobs that ran out of attempts are ready for a worker.
 */
export async function renewEvaluations(gameId: string, playerId: string): Promise<void> {
    // Position zero already points to the starting pair. Unassigned positions
    // have no job to retry and do not match any evaluation ID.
    const ids = db
        .select({ id: racePositionTable.evaluationId })
        .from(racePositionTable)
        .where(and(eq(racePositionTable.gameId, gameId), eq(racePositionTable.playerId, playerId)));

    // Renew only exhausted jobs whose waiting period has passed.
    const now = new Date();
    await db
        .update(evaluationTable)
        .set({ attempts: 0, nextAttemptAt: now, leaseUntil: null })
        .where(
            and(
                inArray(evaluationTable.id, ids),
                gte(evaluationTable.attempts, EVALUATION_MAX_ATTEMPTS),
                eligibleAt(now)
            )
        );
}

/** Return whether the configured search service answers GET /health successfully.
 * Timeout and network failures return false. No evaluation is claimed or changed;
 * callers use this gate so service startup does not consume automatic attempts.
 */
async function isSearchReady(): Promise<boolean> {
    try {
        const response = await fetch(new URL('/health', SETTINGS.searchAgentUrl), {
            signal: AbortSignal.timeout(2_000),
        });
        return response.ok;
    } catch {
        return false;
    }
}

/**
 * Reserve one job for this worker. Other workers can take it if the deadline passes.
 *
 * @param ids - Restrict this claim to the supplied jobs. Omit for the normal queue.
 * @returns A job with its new deadline and attempt count, or undefined if none is due.
 */
async function claimEvaluation(ids?: readonly string[]) {
    return db.transaction(async (transaction) => {
        // Skip rows another worker is claiming. Release this lock before the HTTP call.
        const now = new Date();
        const [candidate] = await transaction
            .select({ id: evaluationTable.id })
            .from(evaluationTable)
            .where(
                and(
                    readyForWorker(now),
                    ids ? inArray(evaluationTable.id, [...ids]) : undefined
                )
            )
            .orderBy(evaluationTable.nextAttemptAt)
            .limit(1)
            .for('update', { skipLocked: true });
        if (!candidate) return undefined;

        // Count an attempt even if the worker exits before it can save the answer.
        const leaseUntil = new Date(Date.now() + EVALUATION_LEASE_MS);
        const [job] = await transaction
            .update(evaluationTable)
            .set({ leaseUntil, attempts: sql`${evaluationTable.attempts} + 1` })
            .where(eq(evaluationTable.id, candidate.id))
            .returning();
        return { ...job, leaseUntil };
    });
}

/**
 * Compute a remaining distance without holding a database connection.
 *
 * @param job - Saved position and the dictionary version that applied when the race began.
 * @returns The outcome to save, or undefined if the service failed.
 */
async function evaluatePosition(job: typeof evaluationTable.$inferSelect) {
    // When the two words match, no more clicks are needed in either game mode.
    if (job.definition.startWord === job.definition.targetWord) {
        return {
            status: 'exact' as const,
            distance: 0,
            graphId: job.expectedGraphId || null,
            stopReason: 'already_at_target',
        };
    }

    // Only a failed request is a search failure. Database errors must reach the worker.
    try {
        const result = await requestDistance(job.definition, { verify: true, expectedGraphId: job.expectedGraphId });
        return {
            status: result.status,
            distance: result.distance,
            graphId: result.graph_id,
            stopReason: result.stop_reason,
        };
    } catch (error) {
        console.error('Challenge evaluation failed:', job.id, error);
        return undefined;
    }
}

/**
 * Claim and evaluate due positions one at a time.
 *
 * @param limit - Maximum attempts in this call, including failed requests. Defaults to one.
 * @param evaluationIds - Restrict work to these jobs. An empty list skips the health check.
 * @returns Number claimed, or null if the service is unavailable. A failed
 * health check leaves every job's attempt count unchanged.
 * @throws Database errors. Results saved before the failure remain available.
 */
export async function processEvaluations(limit = 1, evaluationIds?: readonly string[]): Promise<number | null> {
    if (evaluationIds?.length === 0 || limit <= 0) return 0;
    if (!(await isSearchReady())) return null;

    let processed = 0;
    while (processed < limit) {
        const job = await claimEvaluation(evaluationIds);
        if (!job) break;

        // Wait one minute after the first attempt, then twice as long each time.
        const retryDelayMs = 60_000 * 2 ** (job.attempts - 1);
        const nextAttemptAt = new Date(Date.now() + retryDelayMs);
        const result = await evaluatePosition(job);

        // A temporary outage must not erase a distance found on an earlier attempt.
        const changes = result
            ? { ...result, evaluatedAt: new Date() }
            : { status: job.distance === null ? ('offline' as const) : job.status };

        // A slow worker can finish after another worker has taken over. Only
        // the worker whose deadline is still on the row may publish an answer.
        await db
            .update(evaluationTable)
            .set({ ...changes, leaseUntil: null, nextAttemptAt })
            .where(and(eq(evaluationTable.id, job.id), eq(evaluationTable.leaseUntil, job.leaseUntil)));
        processed++;
    }
    return processed;
}

/** Attach search jobs to this player's unassigned positions after a validated finish.
 * Skip hidden or unfinished races and those played across dictionary versions.
 * Positions use the dictionary version saved when the game started. Two
 * positions with the same words, rules and version share one evaluation.
 * Each position is attached in its own transaction. Calling again resumes partial
 * progress; this function never runs search itself.
 *
 * @param gameId - Game whose recorded positions should receive evaluation references.
 * @param playerId - Owner of the histories supplying each position's words.
 * @returns Resolves after all missing references are attached, or immediately if ineligible.
 * @throws Database errors; references already committed remain attached for the next call.
 */
export async function queueRaceAnalysis(gameId: string, playerId: string): Promise<void> {
    const race = await getPlayerRace(gameId, playerId);
    if (!race?.game || !race.found || !race.dictionaryUnchanged) return;

    // Use the dictionary version that applied when the race started.
    const [baseline] = await db
        .select({ expectedGraphId: evaluationTable.expectedGraphId })
        .from(evaluationTable)
        .where(eq(evaluationTable.id, race.game.evaluationId));

    // The initial position already has its job. A previous run may have
    // attached more jobs before it stopped.
    const positions = await db
        .select()
        .from(racePositionTable)
        .where(
            and(
                eq(racePositionTable.gameId, gameId),
                eq(racePositionTable.playerId, playerId),
                isNull(racePositionTable.evaluationId)
            )
        );

    // Attach each job atomically. A stopped process can safely resume the remaining rows.
    for (const position of positions) {
        const challenge = challengeForGame(
            {
                ...race.game,
                startWord: race.startLinks[position.startIndex].word,
                targetWord: race.targetLinks[position.targetIndex].word,
            },
            baseline.expectedGraphId
        );
        await db.transaction(async (transaction) => {
            const evaluationId = await ensureEvaluation(transaction, challenge);
            await transaction
                .update(racePositionTable)
                .set({ evaluationId })
                .where(
                    and(
                        eq(racePositionTable.gameId, gameId),
                        eq(racePositionTable.playerId, playerId),
                        eq(racePositionTable.moveNumber, position.moveNumber)
                    )
                );
        });
    }
}

/** Attach missing analyses for up to two completed, validated, visible memberships.
 * The worker calls this every turn to pick up saved positions, including positions
 * left unassigned by a restart. No search runs here; queueRaceAnalysis saves jobs.
 */
export async function queueCompletedAnalyses(): Promise<void> {
    // Limit enqueue work per turn so a history backlog does not delay the next search indefinitely.
    const races = await db
        .select({ gameId: racePositionTable.gameId, playerId: racePositionTable.playerId })
        .from(racePositionTable)
        .innerJoin(
            gamePlayerLink,
            and(
                eq(gamePlayerLink.gameId, racePositionTable.gameId),
                eq(gamePlayerLink.playerId, racePositionTable.playerId)
            )
        )
        .where(
            and(
                isNull(racePositionTable.evaluationId),
                eq(gamePlayerLink.found, true),
                isNull(gamePlayerLink.deletedAt),
                eq(gamePlayerLink.dictionaryUnchanged, true)
            )
        )
        .groupBy(racePositionTable.gameId, racePositionTable.playerId)
        .limit(2);
    for (const race of races) await queueRaceAnalysis(race.gameId, race.playerId);
}
