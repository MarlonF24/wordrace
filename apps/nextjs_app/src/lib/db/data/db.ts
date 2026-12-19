import {relations} from "./relations"
import { drizzle } from "drizzle-orm/node-postgres"

import {pool} from "../pool"


/**
 * Drizzle query client exposing game/player tables and their relations over
 * the shared PostgreSQL pool. Column meanings are defined in data/schema.ts.
 */
export const db = drizzle({
  client: pool,
  relations: relations,
})
