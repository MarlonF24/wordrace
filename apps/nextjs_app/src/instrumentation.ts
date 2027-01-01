/** Start the private metrics listener when Next.js starts its server. */

/** Serve metrics only in the Node.js runtime. The edge runtime cannot open an HTTP listener. */
export async function register() {
    if (process.env.NEXT_RUNTIME === 'nodejs') {
        const { SETTINGS } = await import('./settings');
        if (!SETTINGS.metricsPort) return;

        // Keep the Node HTTP server and process metrics out of the edge bundle.
        const { serveMetrics } = await import('./lib/server/metrics');
        serveMetrics(SETTINGS.metricsPort);
    }
}
