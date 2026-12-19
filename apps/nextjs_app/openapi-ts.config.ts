/**
 * Generate the TypeScript search-service client from the local Python OpenAPI URL.
 * Output under src/api-clients/search_agent is generated, not manually maintained.
 * The fetch plugin loads runtime endpoint settings from src/hey-api; the SDK plugin
 * creates typed functions such as searchRegular and searchCollide.
 */
import { defineConfig } from '@hey-api/openapi-ts';

export default defineConfig({
  input: 'http://localhost:8000/openapi.json',
  output: 'src/api-clients/search_agent',
  plugins: [
    {
      name: '@hey-api/client-fetch',
      runtimeConfigPath: './src/hey-api',
    },
    {
      name: '@hey-api/sdk',
    }
  ],
});
