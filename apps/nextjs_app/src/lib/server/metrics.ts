/** Count committed races and time requests to search in the web server and game history worker.
 *
 * Each process keeps its own counters in memory. Prometheus reads them on a
 * separate port and stores the history across application restarts. Never use
 * words, player IDs, game IDs or error messages as labels.
 */
import { createServer } from 'node:http';
import { collectDefaultMetrics, Counter, Histogram, Registry } from 'prom-client';
import { GAME_MODE_VALUES } from '@/lib/game-modes';

/** Create one set of metrics shared by the startup hook and request handlers. */
function createMetrics() {
    const registry = new Registry();

    // A replay starts a new race. A failed transaction contributes neither event.
    const races = new Counter({
        name: 'wordrace_race_events_total',
        help: 'Committed starts and finishes by game mode.',
        labelNames: ['mode', 'event'],
        registers: [registry],
    });
    for (const mode of GAME_MODE_VALUES) {
        races.labels(mode, 'started').inc(0);
        races.labels(mode, 'finished').inc(0);
    }

    // Include network and response validation time. Verification can wait
    // substantially longer than an interactive hint.
    const searchDuration = new Histogram({
        name: 'wordrace_distance_request_seconds',
        help: 'Time waiting for and validating one distance response, including failures.',
        labelNames: ['outcome'],
        buckets: [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 45, 60],
        registers: [registry],
    });
    for (const outcome of ['ok', 'unconfirmed', 'error']) searchDuration.zero({ outcome });
    return { registry, races, searchDuration };
}

// Next.js can bundle the startup hook and route handlers separately. Both
// must use the same registry or the listener will only see empty counters.
const runtime = globalThis as typeof globalThis & { wordraceMetrics?: ReturnType<typeof createMetrics> };
export const metrics = (runtime.wordraceMetrics ??= createMetrics());

/**
 * Start the internal Prometheus endpoint for this process.
 *
 * @param port - An unpublished container port, separate from the public web app.
 * @returns The HTTP server. The worker closes it when polling stops.
 */
export function serveMetrics(port: number) {
    // Collect process CPU and memory alongside the application's counters.
    const { registry } = metrics;
    collectDefaultMetrics({ register: registry });
    const server = createServer(async (request, response) => {
        if (request.method !== 'GET' || request.url !== '/metrics') {
            response.writeHead(404).end();
            return;
        }

        // A failed collection must not look like a healthy process with no jobs.
        try {
            const body = await registry.metrics();
            response.writeHead(200, { 'Content-Type': registry.contentType }).end(body);
        } catch (error) {
            console.error('Could not collect WordRace metrics.', error);
            response.writeHead(500).end();
        }
    });

    // A monitoring outage must not prevent gameplay or keep a stopped worker alive.
    server.on('error', (error) => console.error('Could not serve WordRace metrics.', error));
    return server.listen(port, '0.0.0.0').unref();
}
