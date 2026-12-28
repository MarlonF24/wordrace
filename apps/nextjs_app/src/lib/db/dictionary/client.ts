import {relations} from "./relations"
import { drizzle } from "drizzle-orm/node-postgres"

import { pool } from "../pool"

/**
 * Drizzle query client for dictionary tables over the shared PostgreSQL pool.
 * Raw/processed JSON shapes are defined in dictionary/types.ts and schema.ts.
 */
export const db = drizzle({
  client: pool,
  relations: relations,
})
