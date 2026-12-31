/**
 * Configure Drizzle migration generation for dictionary and live-game schemas.
 * Connection values come from SETTINGS and are URL-encoded individually. schema
 * selects the two TypeScript definitions, out selects the migration directory, and
 * schemaFilter excludes unrelated PostgreSQL schemas such as search.
 */
import { defineConfig } from 'drizzle-kit';
import { SETTINGS } from './src/settings';

// WHATWG URL encoding keeps reserved characters in credentials from corrupting the DSN.
const databaseUrl = new URL('postgresql://localhost');
databaseUrl.username = SETTINGS.dbUser;
databaseUrl.password = SETTINGS.dbPassword;
databaseUrl.hostname = SETTINGS.dbHost;
databaseUrl.port = String(SETTINGS.dbPort);
databaseUrl.pathname = `/${SETTINGS.dbName}`;

export default defineConfig({
    schema: ['./src/lib/db/data/schema.ts', './src/lib/db/dictionary/schema.ts'],
    out: './migrations',
    dialect: 'postgresql',
    dbCredentials: {
        url: databaseUrl.toString(),
    },
    // Exclude unrelated schemas such as search-owned results and embeddings.
    schemaFilter: [SETTINGS.dataSchema, SETTINGS.dictSchema],
});
