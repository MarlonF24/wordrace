# Release data and deploy WordRace

The web application reads the dictionary from PostgreSQL. The default search
service reads a saved copy of the links between words. If the dictionary changes,
make sure both applications use the same set of links.

- For local development, follow [the web setup guide](../apps/nextjs_app/README.md).
- To update a running application, see [production deployment](#production-deployment).
- To populate new tables, see [database bootstrap](#database-bootstrap).
- To change the schema, see [database migration baselines](#database-migration-baselines).

Run repository commands from the root unless a step names another directory.
Keep the existing database and release files backed up before replacing them.

## Prepare a data release

For the default search service you need the compact graph in a Hugging Face
Dataset repository. The build downloads it once. Each request uses the
files in the image. Keep the corresponding raw export for analysis.

For a **new database**, also prepare a dump of the web dictionary. The
embeddings dump is for models that use language vectors. The default
search works without a model or embeddings. A separate Model repository
may contain experimental weights such as `best_CostApproximation.pt`.

Use a new tag for each release. Record the full commit ID so you can
reproduce a build even if a tag moves.

### Export database data

Run from the repository root. Choose new output paths if you need to keep an existing dump.

`pg_dump` accepts a libpq connection URI, so the same commands work with a local service, a Compose container, or a remote PostgreSQL instance. Export the processed dictionary tables for the web app and the embeddings table for learned search; `dictionary_raw` remains an ingestion intermediate:

```bash
WORDRACE_DATABASE_URL='postgresql://user:password@localhost:5432/wordrace'
pg_dump \
  --dbname="$WORDRACE_DATABASE_URL" \
  --data-only \
  --format=custom \
  --table=dictionary.dictionary \
  --table=dictionary.words \
  --file=apps/nextjs_app/dictionary.dump

pg_dump \
  --dbname="$WORDRACE_DATABASE_URL" \
  --data-only \
  --format=custom \
  --table=ml.embeddings \
  --file=apps/search_agent/ml_embeddings.dump
```

Use the libpq `postgresql://` scheme rather than a SQLAlchemy driver scheme such as `postgresql+asyncpg://`. Percent-encode reserved characters in URI credentials. Both dump files and their source JSONL are excluded from Git and Docker build contexts.

### Publish releases

Check the [compact graph files](../apps/search_agent/search/graph/compact/README.md) before uploading. The commands below publish to the named remote repository. Replace `OWNER` and use a new release tag for each release.

The `hf` CLI uses HTTPS and a user access token; it does not use the SSH key configured for Git operations. Authenticate with a fine-grained write token, upload each artifact to its intended repository path, then tag the completed repository states:

```bash
uvx --from huggingface-hub hf auth login

uvx --from huggingface-hub hf upload OWNER/wordrace-data \
  apps/search_agent/search/graph/data graph/data \
  --repo-type dataset \
  --commit-message 'Publish WordRace raw graph v1'
uvx --from huggingface-hub hf upload OWNER/wordrace-data \
  apps/search_agent/search/graph/compact graph/compact \
  --repo-type dataset \
  --commit-message 'Publish WordRace graph v1'
uvx --from huggingface-hub hf upload OWNER/wordrace-data \
  apps/nextjs_app/dictionary.dump database/dictionary.dump \
  --repo-type dataset \
  --commit-message 'Publish WordRace dictionary v1'
uvx --from huggingface-hub hf upload OWNER/wordrace-data \
  apps/search_agent/ml_embeddings.dump database/ml_embeddings.dump \
  --repo-type dataset \
  --commit-message 'Publish WordRace embeddings v1'

uvx --from huggingface-hub hf repos tag create \
  OWNER/wordrace-data v1 --repo-type dataset
```

Set `SEARCH_GRAPH_REPOSITORY` to `OWNER/wordrace-data` and
`SEARCH_GRAPH_REVISION` to the release tag or full commit ID in GitHub's
`production` environment. Give the `HF_TOKEN` secret read access to that
private dataset. A manual search workflow can override the revision for
one build.

To reproduce the release locally, download the raw export. Use an empty
destination or move the existing export out of the way first. Replace
`DATA_REVISION` with the selected release. For the default API and the
array benchmark, [prepare the compact graph](../apps/search_agent/search/graph/compact/README.md)
from that export.

```bash
uvx --from huggingface-hub hf download OWNER/wordrace-data \
  graph/data/nodes.parquet \
  graph/data/edges.parquet \
  graph/data/graph.json \
  --repo-type dataset \
  --revision DATA_REVISION \
  --local-dir apps/search_agent/search
```

### Database bootstrap

Choose database dumps that match the current schema and processed-token format.
The graph revision used by CD does not certify the compatibility of database dumps
stored in the same Dataset repository. Generate replacement dumps from a database
that has the current schema before rebuilding another database.

Download the selected database dumps from the Dataset repository onto Oracle with a temporary read token:

```bash
uvx --from huggingface-hub hf download OWNER/wordrace-data \
  database/dictionary.dump \
  database/ml_embeddings.dump \
  --repo-type dataset \
  --revision DATA_REVISION \
  --local-dir ~/wordrace/bootstrap
```

**Use an empty database.** Start PostgreSQL and make sure the application images are available before running the commands below. Each migration creates the tables needed by the next restore. Duplicate rows make the restore fail.

Restore the dictionary first because each stored word vector references a word in `dictionary.words`. If a later step fails, the earlier restore has already committed. Inspect the database before retrying.

```bash
cd ~/wordrace
docker compose --env-file .env.production --file docker-compose.yml \
  run --rm --no-deps nextjs_migrate
docker compose --env-file .env.production --file docker-compose.yml \
  exec -T db sh -c \
  'exec pg_restore --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  --single-transaction --exit-on-error' \
  < bootstrap/database/dictionary.dump

docker compose --env-file .env.production --file docker-compose.yml \
  run --rm --no-deps search_agent_migrate
docker compose --env-file .env.production --file docker-compose.yml \
  exec -T db sh -c \
  'exec pg_restore --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  --single-transaction --exit-on-error' \
  < bootstrap/database/ml_embeddings.dump
```

Back up PostgreSQL independently. These dumps contain dictionary data and word vectors. They cannot restore players or their progress.

## Production deployment

### Prepare the first deployment

1. Install Docker with the Compose plugin on the Oracle host. Create
   `~/wordrace/.env.production` from [.env.example](../.env.example).
   Set `NEXTJS_APP_IMAGE` and `SEARCH_AGENT_APP_IMAGE` to the repository's
   `main` images on GitHub Container Registry (GHCR).
2. In GitHub's `production` environment, set `ORACLE_HOST`, `ORACLE_USER`,
   `ORACLE_SSH_KEY` and `ORACLE_HOST_FINGERPRINT` as secrets. Use the
   verified SHA-256 fingerprint of the host's SSH key. Set the graph
   variables and `HF_TOKEN` as described in [Publish releases](#publish-releases).
3. Deploy Next.js first. Its migrations create the dictionary schema the
   search migrations need. Deploy the search service next. For an empty
   database, follow [database bootstrap](#database-bootstrap) before play.

### What changes during deployment

The two workflows build ARM64 images and publish them to GHCR. A push to
`main` that touches one application starts its workflow. Changes to shared
deployment files can start both workflows. Each workflow updates its own
`main` tag. Keep the commit-specific image tags for manual rollback.

- [Web deployment](../.github/workflows/deploy-nextjs.yml) stops the web
  app before applying migrations. **Players cannot use the site during
  this step.** If migration fails the app stays stopped for inspection.
  On success the script starts the new image and ensures Caddy is running.
- [Search deployment](../.github/workflows/deploy-search-agent.yml) runs
  Alembic and replaces the search service. The web app stays up.

### Change application settings

Set application runtime settings in the GitHub `production` environment under Settings → Environments → production → Environment variables. Each application has one JSON map:

| GitHub variable | Application |
| --- | --- |
| `NEXTJS_RUNTIME_ENV` | `nextjs_app` |
| `SEARCH_AGENT_RUNTIME_ENV` | `search_agent_app` |

For example, the search-agent map selects the compact graph explicitly:

```json
{
  "SEARCH_ALGORITHM": "uniform_cost",
  "SEARCH_GRAPH_DIR": "/app/search_agent/search/graph/compact",
  "SEARCH_MAX_EXPANSIONS": 500,
  "SEARCH_TIMEOUT_SECONDS": 2
}
```

The Next.js map can contain the cookie age and search timeout:

```json
{
  "PLAYER_COOKIE_MAX_AGE_DAYS": 400,
  "ML_SEARCH_TIMEOUT_SECONDS": 30
}
```

Use strings, finite numbers or booleans. A value of `""` sets an empty
string. A missing key removes the override. Invalid names, nulls, lists
and nested objects fail before the image build. Keep credentials out of
these maps. The generated files are plain text.

After editing a map, run the corresponding workflow. For example, put
`ML_SEARCH_TIMEOUT_SECONDS` inside `NEXTJS_RUNTIME_ENV`. A GitHub variable
with that name alone has no effect. The workflow replaces that app's
complete file under `.runtime/` on the server. An empty map clears all
previous overrides for that app.

[The renderer](../scripts/render-runtime-config.py) preserves literal dollar
signs and shell-like text. [The deployment script](../scripts/deploy-service.sh)
includes the saved files on every run. Their settings take precedence over
the base Compose file, including values read from `.env.production`.
Build arguments, images and port mappings are configured separately.

If you run Compose yourself, include the app's saved file after the base
file. From `~/wordrace` on the server, use the following command to apply
a search setting change.

```bash
# Recreate the search service using the same persisted runtime settings as GitHub deployments.
docker compose --env-file .env.production --file docker-compose.yml \
  --file .runtime/search_agent_app.compose.json up -d --no-deps search_agent_app
```

Omit the second `--file` if the workflow has never created it. Compose
then uses the base file and `.env.production`. Use `up -d` to recreate a
container after changing its environment. A restart keeps the old values.

### Inspect the production database

PostgreSQL is bound to `127.0.0.1:${DB_HOST_PORT:-5432}` on the Oracle host. To inspect production from a local database client without exposing PostgreSQL to the internet, open an SSH tunnel:

```bash
ssh -N -L 15432:127.0.0.1:5432 ORACLE_USER@ORACLE_HOST
```

While that command is running, connect pgAdmin to `127.0.0.1:15432` with the production database name, user, and password. Keep TCP port `5432` closed in Oracle's public ingress rules.

## When the dictionary changes

- If the way we split text or interpret sections changes, follow the
  [dictionary rebuild guide](../apps/nextjs_app/src/lib/db/dictionary/README.md).
  A change to property names alone can use a migration, as `expand_token_keys` does.
- If `all_links` or the vocabulary changes, create a new raw export and
  [build a matching compact graph](../apps/search_agent/search/graph/compact/README.md).
  Publish both before switching `SEARCH_GRAPH_REVISION`.
- If queries slow down after `drizzle push`, check whether it recreated
  the dictionary table. Verify your backup and raw data before rebuilding.

## Database migration baselines

Fresh databases apply the Drizzle function migration before the generated table
migration. PostgreSQL functions use custom SQL because the installed Drizzle version
does not declare them in the TypeScript schema. The generated `all_links` column
qualifies its extraction function with the configured dictionary schema.

From `apps/nextjs_app`, create a custom SQL migration with
`bunx drizzle-kit generate --custom --name=descriptive_name`, and generate table
changes with `bunx drizzle-kit generate --name=descriptive_name`. Edit the SQL of
the custom migration, then apply both with `bun run db:migrate`. Keep the initial
function migration's schema creation ahead of its function; the initial table
migration omits the duplicate `CREATE SCHEMA` emitted by the generator.

From `apps/search_agent`, use the project environment to run Alembic. The initial Alembic revision creates the vector extension, embedding table, and
cosine-neighbor index. It accepts multiword vocabulary keys and contains no graph
IDs. Create later changes with `alembic revision --autogenerate -m description`
and inspect the generated SQL operations before applying `alembic upgrade head`.

Replacing a migration history is a one-time maintenance operation, separate from
CD. Validate the new chain on an empty database, back up the existing ledgers, and
compare the existing schema with the fresh result before replacing its migration
records. Stamping records an already matching schema; it does not apply schema
changes. Existing dictionary, vector, player, and game rows can be preserved.
Never clear migration records and rerun initial table creation against populated
tables. For a deliberate database rebuild, back up data and restore compatible
bootstrap dumps after applying the fresh migrations.
