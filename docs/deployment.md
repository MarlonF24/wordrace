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
search works without a model or embeddings. For learned search, [publish a complete model release](#check-or-deploy-a-trained-model).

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
  --table=search.embeddings \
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

If you plan to restore word vectors, check the table name inside the archive
before loading any rows. From `~/wordrace` with PostgreSQL running, check for
`TABLE DATA search embeddings` in the output.

```bash
# List the archive contents without changing the database.
docker compose --env-file .env.production --file docker-compose.yml \
  exec -T db pg_restore --list < bootstrap/database/ml_embeddings.dump
```

An older dump may list `ml embeddings`. The new migrations create
`search.embeddings`. Renaming the dump file does not change the table name it
contains. Export the vectors again from a migrated database before restoring them.
For the default search you can omit the vector restore. Still run both migrations.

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

**Upgrading an existing database to race records clears saved games and
moves once.** The old histories cannot establish whether each move was legal
or which side moved first when Collide timestamps tie. The `race_records`
migration keeps players, dictionary entries and word vectors. Back up
`games` and `game_player_link` before deploying if you want to keep a copy.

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
  app and its game history worker before applying migrations. **Players cannot use the site during
  this step.** If migration fails, both processes stay stopped for inspection.
  On success the script starts the web app, waits for it to respond, then
  starts the worker and ensures Caddy is running. It then recreates
  Prometheus and Grafana with the files in [monitoring/](../monitoring/).
  Changes under that directory also trigger this workflow. The metrics
  history stays in the `prometheus_data` volume.
- [Search deployment](../.github/workflows/deploy-search-agent.yml) runs
  Alembic and replaces the search service. The web app stays up.

### Deploy race records

Deploy both applications from the same commit. The workflows run one at
a time. Until both finish, a hint request can fail because the new web
app calls `/distance` and uses `regular` for games with a fixed target.

The web migration creates the evaluation and position tables. Each game
now requires a starting evaluation. The search migration moves word vectors
and creates the cache. Neither workflow exports a dictionary or decides
which graph matches it. Before starting games, follow
[Enable verified distances](exploration.md#enable-verified-distances) and
set `DICTIONARY_GRAPH_ID` in `NEXTJS_RUNTIME_ENV`.

After deployment, try hints in Regular and Collide. Open the review for
a completed race. With uniform-cost search and a matching graph, the
worker can verify the minimum and compare it with the player's moves.

### Check or deploy a trained model

Keep `SEARCH_ALGORITHM` set to `uniform_cost` in `SEARCH_AGENT_RUNTIME_ENV`
for normal operation. You can check a candidate without switching the site.

1. Choose one trusted [training output](../apps/search_agent/search/generalised_search/scoring/heuristic/learned/EXPERIMENTS.md).
   Upload the complete serving directory to `serving/` in a private Hugging Face
   **Model** repository. It must include `serving.json` (format 3), `graph.json`,
   `nodes.parquet`, the model and all referenced tables. A weights file alone
   cannot tell the service how to calculate the inputs. Only load models from
   a trusted publisher because loading a Joblib file can execute code.
2. In GitHub's `production` environment, set `SEARCH_MODEL_REPOSITORY` to
   the repository name including the owner and `SEARCH_MODEL_REVISION` to
   the full 40-character commit ID. Give `HF_TOKEN` read access to both
   the model and the graph dataset. Leave `SEARCH_MODEL_PATH` out of the
   runtime settings. The workflow supplies it.
3. In **Actions → Deploy search agent → Run workflow**, select
   **Load the pinned model on ARM without publishing or deploying**.
   The runner builds the ARM image, downloads the model separately and
   opens it through the same read-only mount as production. Look for
   “Loaded the model and its input tables for both game modes.” This run
   skips publishing and server access. It does not check the live database
   or measure search quality.
4. Before switching, confirm the model uses the playable dictionary and
   that `search.embeddings` contains the vectors used in training if the
   model needs them. Test both modes and held-out rules. Learned search
   can supply hints but cannot certify public distance records.
5. To switch, set `SEARCH_ALGORITHM` to `learned` in `SEARCH_AGENT_RUNTIME_ENV`.
   Run the search workflow with the check-only option **off**. After
   validating the model, the workflow copies it under
   `.runtime/models/<commit>/serving` on the host. The service reads it
   from `/model`. Allow enough disk space for the new and previous releases.
   A failed download or load stops the workflow before it replaces the service.

To return to uniform-cost search, set `SEARCH_ALGORITHM` to `uniform_cost`
and run the workflow again. That deployment removes the mount. The server
keeps previously downloaded files until you remove them.

### Change application settings

In GitHub, open **Settings → Environments → production → Environment variables**.
Set each of the following variables to a JSON object. The web app and its worker
share their settings so they agree on the database and dictionary version.

| GitHub variable | Application |
| --- | --- |
| `NEXTJS_RUNTIME_ENV` | `nextjs_app` and `game_history_worker` |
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

[The renderer](../scripts/runtime_config.py) preserves literal dollar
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

### Check search and game history activity

Start with the [WordRace dashboard](monitoring.md). It displays the share
of cache lookups that returned a usable answer. The log query below answers
a slightly different question. It counts every completed search, even if
the algorithm skipped the cache because it had no fixed dictionary version.

Run these commands from `~/wordrace` on the production host. They read
the running services and leave the deployment unchanged.

**How often did search reuse an answer?** Count completed requests in the
last 24 hours of available logs. This prints totals without displaying
players' words or solution paths.

```bash
docker compose --env-file .env.production --file docker-compose.yml \
  logs --since 24h --no-color --no-log-prefix search_agent_app |
awk '
  / search completed: .* source=(cache|solver)\.$/ {
    total++
    if ($NF == "source=cache.") hits++
  }
  END {
    if (total) printf "%d of %d completed searches used the cache (%.1f%%)\n", hits, total, 100 * hits / total
    else print "No completed searches in these logs."
  }'
```

For example, 40 cached answers out of 100 completed requests means the
solver ran 60 times. This includes hints and requests to verify a saved
race. A solver run also counts when the database was unavailable or the
algorithm skipped the cache. A web request that reused a saved evaluation
without calling search never reaches these logs.

An empty result means there were no matching lines in the retained logs.
Check that the deployed version logs `source=cache` and `source=solver`.
Replacing the container or rotating its logs can shorten the time covered.

**Is the worker keeping up?** Count the current jobs by status. The query
uses the default `public` schema. If the deployment sets a different
`DATA_SCHEMA`, use that schema in the query.

```bash
docker compose --env-file .env.production --file docker-compose.yml \
  exec -T db sh -c 'exec psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
SELECT status, count(*) AS jobs
FROM public.challenge_evaluations
GROUP BY status
ORDER BY status;
SQL
```

Several games can share one job. Compare the counts a few minutes apart.
If `pending` grows or many jobs stay `offline`, check the worker and search
logs. Search logs may contain solutions, so keep them private.

```bash
# Inspect recent failures and the current CPU and memory use of each container.
docker compose --env-file .env.production --file docker-compose.yml \
  logs --since 10m game_history_worker search_agent_app
docker compose --env-file .env.production --file docker-compose.yml stats --no-stream
```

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

Run Alembic from `apps` so it can import the `search_agent` package.
The [search migration guide](../apps/search_agent/db/search/README.md#apply-or-reverse-the-migration)
explains how to apply or reverse the move from `ml.embeddings` to `search.embeddings`.

When you change a search table, generate a draft migration against a development
database that already has the previous revisions. Replace `description` with
the purpose of the change. Inspect the generated operations before applying them.

```bash
# Compare the search table definitions with the development database.
uv run --project search_agent --env-file ../.env alembic -c search_agent/alembic.ini revision --autogenerate -m description
```

Replacing a migration history is a one-time maintenance operation, separate from
CD. Validate the new chain on an empty database, back up the existing ledgers, and
compare the existing schema with the fresh result before replacing its migration
records. Stamping records an already matching schema; it does not apply schema
changes. Existing dictionary, vector, player, and game rows can be preserved.
Never clear migration records and rerun initial table creation against populated
tables. For a deliberate database rebuild, back up data and restore compatible
bootstrap dumps after applying the fresh migrations.

## Game history worker

**First deployment after the service rename.** If the host still runs
`nextjs_evaluations`, stop and remove that container using the old Compose
file before pushing. Otherwise it can keep processing games alongside the
new worker. From `~/wordrace` on the host, run the following command.

```bash
docker compose --env-file .env.production -f docker-compose.yml rm --stop --force nextjs_evaluations
```

In `.runtime/nextjs_app.compose.json`, change the service key
`nextjs_evaluations` to `game_history_worker` if present. Both workflows
read this file, and the search deployment may run before the web workflow
replaces it. These steps leave saved games and pending jobs in PostgreSQL.

The web image also runs `game_history_worker`. This process asks the search API
to verify distances, analyzes completed routes and removes deleted games
after the Undo period expires.
See [the exploration guide](exploration.md) before setting `DICTIONARY_GRAPH_ID`;
that setting declares that the compact graph matches the playable dictionary.
The deployment script stops the worker before web migrations and recreates it
afterward. Web runtime overrides apply to both processes.
