// src/hey-api.ts
import type { CreateClientConfig } from './api-clients/search_agent/client/types.gen';
import { SETTINGS } from './settings';

/**
 * Apply the server-configured base URL to the generated search-service client.
 *
 * @param config - Generated client's initial options, retained except for baseUrl.
 * @returns Client options targeting SETTINGS.searchAgentUrl. Keep service-location
 * configuration here rather than editing files under api-clients/search_agent.
 */
export const createClientConfig: CreateClientConfig = (config) => ({
  ...config,
  // Server-side API calls use the Compose service URL in production.
  baseUrl: SETTINGS.searchAgentUrl,
});
