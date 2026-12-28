# WordRace

WordRace is a monorepo for a multiplayer word-link game and its route-hint service. Players click words embedded in definitions and lexical fields to move from a start word toward a target word. Collide mode gives each player two lanes, one from each end, and ends when both lanes meet.

## Mental Model

The repository contains two independently deployable applications:

- `apps/nextjs_app`: Next.js routes, game UI, Drizzle schemas, migrations, and dictionary ingestion.
- `apps/search_agent`: FastAPI search endpoints, exact graph search, optional learned-cost inference, and search-data migrations.

PostgreSQL is shared by both applications. Caddy exposes only Next.js; the web container calls the search agent over the private Compose network.

The database is split into two logical schemas:

- `dictionary`: source and processed lexical data. The processed `dictionary` table stores rich JSONB entries and a generated `all_links` field for graph/search consumers.
- `data` or `public`: player IDs, games, and each player's race history for a game.

## Game Flow

1. `src/proxy.ts` assigns each browser a long-lived `playerId` cookie.
2. `src/app/start-game-form.tsx` collects start/target words, game mode, lemmatization, and selected lexical fields.
3. `src/app/start-game-action.ts` calls `DATA_DB.createGame`.
4. `src/lib/db/data/service.ts` normalizes both endpoints, validates dictionary availability and Wink POS rules, creates the game, and joins the creating player.
5. `src/app/game/[gameId]/page.tsx` loads the current game/player link and chooses normal or collide lane rendering.
6. `src/app/game/[gameId]/rich-text-renderer.tsx` renders legal rich tokens as buttons and submits clicks to `addRaceStep`, which revalidates the persisted game rule before appending the step.
7. `apps/nextjs_app/src/app/api/search-difficulty/route.ts` optionally asks `search_agent` for a route hint after the current game state is loaded.

## Rich Text And Links

Dictionary prose is stored as `RichText`, an array of strings and `RichToken` objects:

```ts
type RichToken = {
    lemma: string;
    pos: WinkPosTag;
    word: string;
};
```

- `word` is the displayed surface word.
- `lemma` is the lemma used when a game is configured with lemmatization.
- `pos` is the uppercase Wink NLP part-of-speech tag used by games and search.

`LexicalEntry.pos` deliberately remains the lowercase Wiktionary vocabulary from
the source data. `RichToken.pos`, race history, game availability, graph edges, and
route-search constraints use Wink POS. These are different facts and are not
converted into one another.

`RichTextRenderer` applies `game.availablePos` to every rich token, whether it
came from prose, an example, a category, or an explicit lexical field. Normal
mode enables every Wink tag. Collide mode disables `ADP`, `AUX`, `CCONJ`, `DET`,
`PART`, `PRON`, and `SCONJ`. Dictionary record loading still displays every
matching Wiktionary entry; there is no dictionary-entry POS lock.

## Dictionary Processing

The dictionary seed pipeline lives in `src/lib/db/dictionary/seed.ts`.

- Raw Kaikki/Wiktionary JSONL is loaded into `dictionary_raw`.
- Raw entries are grouped by lowercased word.
- `processRawEntry` converts raw entries into display-ready `LexicalEntry` objects.
- `tokenizeToRichText` converts glossary/example text and displayed object fields into rich tokens.
- `processSenses` turns repeated Wiktionary gloss paths into a tree of `GlossNode`s so the UI can render nested senses without repeating shared parent gloss text.

The generated `all_links` column is shaped for graph/search consumers as
`word|lemma -> lexical key -> POS -> words`. Search selects the `word` or `lemma` root once,
then applies dictionary-section and part-of-speech constraints used by game
rules and route hints.

```json
{
    "word": {
        "glosses": {
            "NOUN": ["dog"]
        },
        "synonyms": {
            "NOUN": ["hound"]
        }
    }
}
```

Changes to token values or link extraction require rebuilding processed dictionary JSON and regenerating the search graph files. The `expand_token_keys` migration changes property names while preserving values and links; existing graph files, embeddings, and trained models remain valid.

## Commands

Run frontend commands from `apps/nextjs_app`:

```bash
bun run dev
bunx tsc --noEmit
bun run lint
bun run build
bun run db:migrate
bun run db:push
bun run db:dictionary import-raw
bun run db:dictionary rebuild-processed
bun run db:dictionary sync-vocabulary
```

`bun run lint` should complete without errors or warnings.

Run search-agent commands from the repository root:

```bash
uv run --directory apps --project search_agent python -m search_agent.main --help
uv run --directory apps --project search_agent python -m pytest search_agent/tests
```

## Environment

The Next.js server resolves database, schema, seed, and search-service values through `tydantic-settings`, which validates and coerces them into one immutable `SETTINGS` object. The search agent uses the equivalent `pydantic-settings` boundary. Browser components import only environment-free game metadata, so settings and database credentials remain server-only.

- `DICT_SCHEMA`: schema for dictionary tables.
- `DATA_SCHEMA`: schema for game/player tables, defaulting to `public`.
- Standard Postgres connection values used by the DB clients and seed scripts.
- `DB_HOST_PORT`: loopback-only host port for PostgreSQL, defaulting to `5432`.
- `SEED_DATA_PATH`: JSONL source path used by the dictionary seed script.
- `SEARCH_AGENT_URL`: base URL for the optional FastAPI `search_agent` route-hint service.
- `SEARCH_AGENT_PORT`: internal and optional local host port for the search API, defaulting to `8000`.
- `PLAYER_COOKIE_MAX_AGE_DAYS`: lifetime of the anonymous player cookie, defaulting to `400` days.
- `ML_SEARCH_TIMEOUT_SECONDS`: maximum time to wait for a route hint, defaulting to `10` seconds.
- `MAX_FILTERED_GRAPH_CACHE_SIZE`: maximum number of filtered igraphs retained in memory, defaulting to `4`.

## Containers

Copy `.env.example` to `.env` for local Compose use. Search-agent builds package a pinned compact graph from the Hugging Face Dataset repository. `SEARCH_ALGORITHM=uniform_cost` selects the production default.

```bash
docker compose config
docker compose up --build
```

Compose stops the web app before running its Next.js migrations and starts the new image after they succeed, then runs the search-agent Alembic migration before starting the API. Deployment applies forward migrations and preserves existing data and migration records; it never resets a database automatically. PostgreSQL uses the pgvector image required by the `ml.embeddings` table. Dictionary and embedding imports are explicit bootstrap operations, so ordinary app deployments never reseed production data.

## Model And Data Releases

Hugging Face stores two private repositories with distinct responsibilities:

- A Model repository contains `best_CostApproximation.pt`.
- A Dataset repository contains the graph Parquets plus `dictionary.dump` and `ml_embeddings.dump`.

Matching release tags are convenient labels, while full commit IDs provide strict immutability. A Hugging Face Collection may group the repositories for navigation but is not part of deployment.

Production search-agent images contain `graph/compact/nodes.parquet` and the
`graph/compact/tagged/` incoming/outgoing adjacency arrays. Bidirectional uniform-cost
search uses these saved relations directly and filters rule labels per request.
No model download or database query is needed for traversal. Keep the snapshot aligned
with dictionary data. See the [search deployment guide](apps/search_agent/README.md)
for file layout and limits. Database dumps remain initial PostgreSQL bootstrap inputs.


### Export database data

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

Configure the GitHub `production` environment with these repository variables:

- `SEARCH_GRAPH_REPOSITORY` and `SEARCH_GRAPH_REVISION` for the Dataset repository containing `graph/compact/nodes.parquet`, `graph/compact/graph.json`, and `graph/compact/tagged/`.

Repository values use `OWNER/name`; revisions use a tag or full commit ID. Give the GitHub `HF_TOKEN` secret fine-grained read access to the private Dataset repository. GitHub Actions receives it only while building the image. A manual search-agent workflow run can override the graph revision; ordinary runs use the configured repository variables.

Developers who need the exact graph release can download it into the local paths expected by training and benchmark commands:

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

Run both schema migrations before restoring their corresponding data. These commands deliberately fail on duplicate rows, making bootstrap an explicit empty-database operation:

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

Restore the dictionary first because `ml.embeddings.word` references `dictionary.words.word`. Back up PostgreSQL independently; release artifacts reproduce derived data but do not replace operational backups.

## Production Deployment

The two path-filtered workflows build ARM64 images in GHCR and update only their own Compose service on the Oracle host:

- `deploy-nextjs.yml` reacts to `apps/nextjs_app`, stops `nextjs_app`, runs web migrations, starts the new web image, and reconciles Caddy. Requests are unavailable while migrations run; a migration failure leaves the web app stopped for operator review.
- `deploy-search-agent.yml` reacts to `apps/search_agent`, runs Alembic, and replaces only `search_agent_app`.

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

String, numeric, and boolean values are accepted; use an empty string to pass an empty environment value. Nulls, arrays, nested objects, and invalid environment variable names are rejected before the image build. Application settings are validated by the application at startup. Keep credentials in GitHub secrets or the server environment file.

The workflows render these maps as `.runtime/nextjs_app.compose.json` and `.runtime/search_agent_app.compose.json`, copy the selected application's file to the server, and apply the persisted overrides through `scripts/deploy-service.sh`. Settings override the base Compose service environment, including values interpolated from `.env.production`. Dollar signs and shell-like text are passed literally. Adding a supported application setting to its JSON map requires no workflow or Compose edits. Build arguments, image selection, published ports, and other deployment infrastructure remain configured separately.

After editing a map, manually run the corresponding deployment workflow. Removing a key restores the base Compose value or application default on the next deployment; an empty map removes all GitHub overrides for that application. The complete file is replaced on each deployment, so deleted keys do not linger. Individual GitHub variables such as `ML_SEARCH_TIMEOUT_SECONDS` are not read by these workflows; place them inside the appropriate map.

Overrides persist on the server and are included when `scripts/deploy-service.sh` is run directly. For manual Compose commands, include the relevant override explicitly:

```bash
# Recreate the search service using the same persisted runtime settings as GitHub deployments.
docker compose --env-file .env.production --file docker-compose.yml \
  --file .runtime/search_agent_app.compose.json up -d --no-deps search_agent_app
```

Before the first workflow deployment has created that file, omit the second `--file`. A plain Compose command without the override uses the base file and `.env.production` instead. For configuration-only changes, `up -d` recreates a changed container; `restart` retains the container's existing environment.

Provision Docker with the Compose plugin on the Oracle instance, then create `~/wordrace/.env.production` from `.env.example`. Point `NEXTJS_APP_IMAGE` and `SEARCH_AGENT_APP_IMAGE` at this repository's GHCR `main` tags. `SEARCH_ALGORITHM` defaults to `uniform_cost`. To change it, edit `.env.production` or the GitHub runtime map, then recreate the search-agent service. A persisted GitHub override takes precedence when its Compose file is included. Deploy Next.js once before the first search-agent deployment so the referenced dictionary schema exists.

PostgreSQL is bound to `127.0.0.1:${DB_HOST_PORT:-5432}` on the Oracle host. To inspect production from a local database client without exposing PostgreSQL to the internet, open an SSH tunnel:

```bash
ssh -N -L 15432:127.0.0.1:5432 ORACLE_USER@ORACLE_HOST
```

While that command is running, connect pgAdmin to `127.0.0.1:15432` with the production database name, user, and password. Keep TCP port `5432` closed in Oracle's public ingress rules.

Configure the GitHub `production` environment with these secrets:

- `ORACLE_HOST`, `ORACLE_USER`, and `ORACLE_SSH_KEY` for deployment access.
- `ORACLE_HOST_FINGERPRINT`, containing the verified SHA-256 fingerprint of the Oracle SSH host key.
- `HF_TOKEN` with read access to the private Hugging Face Dataset repository.

Each workflow updates one `main` image tag and invokes Compose with `--no-deps` for that application. SHA image tags remain in GHCR for traceability and manual rollback; deploying one application does not restart the other.

The search Dockerfile uses uv to install the locked Python environment and Docker to build the deployable OCI image. `uv build` is intentionally not part of this flow: it creates Python wheels and source distributions, while `search_agent` is an application run from its source tree rather than a reusable package.

## Operational Notes

- Rebuild processed dictionary data when token values, lexical-field processing, or tokenization behavior change. Property-name conversions can use a migration, as `expand_token_keys` does.
- Regenerate and publish `apps/search_agent/search/graph/data/*.parquet` after reseeding dictionary data that changes `all_links`, then update `SEARCH_GRAPH_REVISION` to that dataset release.
- If `drizzle push` makes dictionary performance worse, reseed the dictionary data; the local note in `apps/nextjs_app/src/lib/db/dictionary/README.md` records this failure mode.
- Avoid adding compatibility layers for old rich-token JSON shapes unless there is an explicit migration requirement.

## Credits And Data Sources

Dictionary entries come from [English Wiktionary](https://en.wiktionary.org/),
extracted into JSONL by [Wiktextract](https://github.com/tatuylonen/wiktextract)
and distributed through [Kaikki.org](https://kaikki.org/dictionary/English/index.html).
The seed pipeline processes those entries into the text, lexical fields, and links
used by the game. The exported search graph is derived from those processed links.

Kaikki requests the following citation when its data is used in academic research:

Tatu Ylonen (2022). *Wiktextract: Wiktionary as Machine-Readable Structured Data*.
Proceedings of the 13th Language Resources and Evaluation Conference (LREC),
pp. 1317–1325.

### Licenses

The project's source code uses the [MIT License](LICENSE). Dictionary content retains
its upstream licensing and attribution requirements; see
[Wiktionary's copyright information](https://en.wiktionary.org/wiki/Wiktionary:Copyrights).
The code license does not replace the terms for imported dictionary content, models,
or other third-party assets.

### Database migration baselines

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

The initial Alembic revision creates the vector extension, embedding table, and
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
