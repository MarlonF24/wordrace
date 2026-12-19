import { Pool } from "pg"
import { SETTINGS } from '@/settings';

/**
 * Shared PostgreSQL connection pool for the web application's dictionary and
 * game query clients. Credentials come from SETTINGS; modules acquire connections
 * as needed rather than maintaining a separate pool for each schema.
 */
export const pool = new Pool({
  user: SETTINGS.dbUser,
  host: SETTINGS.dbHost,
  database: SETTINGS.dbName,
  password: SETTINGS.dbPassword,
  port: SETTINGS.dbPort,
})
