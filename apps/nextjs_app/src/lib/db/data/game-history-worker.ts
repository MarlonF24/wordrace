/** Run the game history worker to analyze saved games and finish delayed deletions.
 * Running or importing this script starts processing immediately using SETTINGS.
 * Normally it polls until SIGINT or SIGTERM. With --once it processes due searches
 * until none remain and exits without waiting for future retries; unavailable search
 * causes that mode to fail. Each turn also purges up to twenty expired deletions;
 * --once does not promise to drain that separate backlog. The pool closes on exit.
 */
import { setTimeout } from 'node:timers/promises';
import { Gauge } from 'prom-client';
import { SETTINGS } from '@/settings';
import { metrics, serveMetrics } from '@/lib/server/metrics';
import { countReadyEvaluations, processEvaluations, queueCompletedAnalyses } from './evaluations';
import { purgeDeletedGames } from './history-deletion';
import { pool } from '../pool';

const once = process.argv.includes('--once');

// Only the worker queries the queue, once per scrape. An empty queue and
// an unreachable search API both stop work, so report readiness separately.
const searchReady = new Gauge({
    name: 'wordrace_game_history_worker_search_ready',
    help: 'Whether the game history worker could reach the search API on its last check.',
    registers: [metrics.registry],
});
new Gauge({
    name: 'wordrace_evaluations_ready',
    help: 'Shared evaluations ready for a worker to claim now.',
    registers: [metrics.registry],
    async collect() {
        this.set(await countReadyEvaluations());
    },
});
const server = SETTINGS.metricsPort && !once ? serveMetrics(SETTINGS.metricsPort) : undefined;

// Cancellation interrupts the idle wait; an active request finishes within its lease.
const shutdown = new AbortController();
process.once('SIGINT', () => shutdown.abort());
process.once('SIGTERM', () => shutdown.abort());
try {
    let waitingForSearch = false;
    do {
        // Expired deletions must finish even when the search service is unavailable.
        await purgeDeletedGames();
        // Queue saved positions even during an outage. Only a successful health
        // check allows processEvaluations to consume an attempt.
        await queueCompletedAnalyses();
        const processed = await processEvaluations();
        searchReady.set(processed === null ? 0 : 1);
        if (processed === null) {
            if (!waitingForSearch)
                console.log('Waiting for the search service to become ready; evaluation attempts are preserved.');
            waitingForSearch = true;
            if (once) throw new Error('Search service is not ready. Start search before processing evaluations.');
            await setTimeout(2_000, undefined, { signal: shutdown.signal });
            continue;
        }
        if (waitingForSearch) console.log('Search service is ready. Processing evaluations.');
        waitingForSearch = false;

        // One-shot mode drains due work without sleeping until the next retry.
        if (once && !processed) break;
        if (!processed) await setTimeout(2_000, undefined, { signal: shutdown.signal });
    } while (!shutdown.signal.aborted);
} catch (error) {
    if (!shutdown.signal.aborted) throw error;
} finally {
    server?.close();
    await pool.end();
}
