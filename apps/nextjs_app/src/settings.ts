/** Typed, immutable server configuration resolved from environment variables. */

import { Settings, createSyncSettings, fromEnvironmentSync } from 'tydantic-settings';

/** The game history worker reserves a position for one minute. Reserve five seconds to save its answer. */
export const EVALUATION_LEASE_MS = 60_000;
const MAX_VERIFICATION_SECONDS = EVALUATION_LEASE_MS / 1_000 - 5;

/**
 * Validated server settings read from environment variables by SETTINGS.
 * The fields below describe the application's own options; database credentials
 * are used only by server-side modules.
 */
const settingsSchema = Settings({
    /** Internal Prometheus port for this process. Omit it to disable the listener. */
    metricsPort: Settings.Optional(Settings.Number({ minimum: 1, maximum: 65_535 })),
    /** Hostname of the PostgreSQL server used by the web application's database pools. */
    dbHost: Settings.String({ default: 'localhost', minLength: 1 }),
    /** PostgreSQL TCP port, from 1 through 65535. */
    dbPort: Settings.Number({ default: 5432, minimum: 1, maximum: 65_535 }),
    /** PostgreSQL database containing dictionary and game schemas. */
    dbName: Settings.String({ default: 'wordrace', minLength: 1 }),
    /** PostgreSQL account used to read dictionary data and update game state. */
    dbUser: Settings.String({ default: 'postgres', minLength: 1 }),
    /** Password for dbUser. Supply deployments through environment configuration. */
    dbPassword: Settings.String({ default: '12345678', minLength: 1 }),
    /** PostgreSQL schema containing players, games, and move histories; public by default. */
    dataSchema: Settings.String({ default: 'public', minLength: 1 }),
    /** PostgreSQL schema containing imported and processed dictionary records. */
    dictSchema: Settings.String({ default: 'dictionary', minLength: 1 }),
    /**
     * Lifetime in days assigned to the browser's playerId cookie by proxy.ts.
     * The cookie identifies a player; it does not store race progress.
     */
    playerCookieMaxAgeDays: Settings.Number({ default: 400, minimum: 1 }),
    /**
     * Maximum seconds the web API waits for one search-service request before
     * reporting Offline. This is a request timeout, not a graph-depth limit.
     */
    mlSearchTimeoutSeconds: Settings.Number({ default: 10, minimum: 1 }),
    /** Maximum seconds to wait for search when analyzing a saved position. */
    verificationRequestTimeoutSeconds: Settings.Number({ default: 40, minimum: 1, maximum: MAX_VERIFICATION_SECONDS }),
    /** Graph identity declared to match the playable dictionary. Empty disables public proof claims. */
    dictionaryGraphId: Settings.String({ default: '' }),
    /** Base URL of the Python route-search service, used by the generated client. */
    searchAgentUrl: Settings.String({
        default: 'http://localhost:8000',
        minLength: 1,
    }),
    /**
     * Optional filesystem path to the raw dictionary JSONL file used by the importer.
     * Normal gameplay does not read this source file.
     */
    seedDataPath: Settings.Optional(Settings.String({ minLength: 1 })),
});

/**
 * Immutable validated settings resolved when this server module is imported.
 * Nested environment-variable names use two underscores. Field meanings and
 * defaults are defined in settingsSchema.
 */
export const SETTINGS = createSyncSettings(settingsSchema, [fromEnvironmentSync()], { nestingSeparator: '__' });
