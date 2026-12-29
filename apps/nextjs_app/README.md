# Run WordRace locally

You can play a complete race with Bun, PostgreSQL and three dictionary entries.
The Python service is optional. In **Game options**, turn off **Route hints**
if you have not prepared a [search graph](../search_agent/search/graph/compact/README.md).

## Prepare a development database

Use an **empty local database**. The import below can replace existing dictionary
entries. If you already have data you want to keep, skip the sample import and
follow the [dictionary guide](src/lib/db/dictionary/README.md).

From the repository root, copy [.env.example](../../.env.example) to `.env` if
you have no local configuration yet. Set `DB_NAME`, `DB_USER` and `DB_PASSWORD`.
For an existing PostgreSQL server, set `DB_HOST` and `DB_PORT` to reach it.
Alternatively, start only the database with Docker Compose.

```bash
# From the repository root, wait until the database is ready.
docker compose up -d --wait db
```

Compose publishes PostgreSQL on `DB_HOST_PORT`. When running Bun on the host,
set `DB_PORT` to the same port. Use the default schema names `public` and
`dictionary` with the checked-in migrations.

```bash
# Run this and the remaining commands from the web application directory.
cd apps/nextjs_app
bun install --frozen-lockfile
bun --env-file=../../.env run db:migrate
```

## Try a three-word dictionary

**Only run this on a disposable database.** The first command that writes to
PostgreSQL can clear `dictionary_raw`. The next replaces the dictionary the
game reads. Each line in this example is one complete JSON object.

```bash
# Create a small file where both dog and cat lead to pet.
sample=$(mktemp)
cat > "$sample" <<'JSON'
{"word":"dog","pos":"noun","senses":[{"glosses":["a pet"]}]}
{"word":"cat","pos":"noun","senses":[{"glosses":["a pet"]}]}
{"word":"pet","pos":"noun","senses":[{"glosses":["cat or dog"]}]}
JSON

# Load the file, build the entries and register their spellings for graph export.
SEED_DATA_PATH="$sample" bun --env-file=../../.env run db:dictionary import-raw
bun --env-file=../../.env run db:dictionary rebuild-processed
bun --env-file=../../.env run db:dictionary sync-vocabulary
```

The rebuild should report three converted words and zero skipped words.
If a command fails, stop and inspect the error before continuing.

## Play

```bash
# Start Next.js with the same database settings used for migration.
bun --env-file=../../.env run dev
```

Open [localhost:3000](http://localhost:3000). Choose **dog** and **cat**, keep
Definitions selected under **Game options** and start a normal race. Click **pet**, then **cat**.
Try Collide with the same words and click **pet** on each side.

See [how the pages handle moves](src/app/README.md) and
[how the database records a race](src/lib/db/README.md).

## Check a change

```bash
# Check dictionary conversion and hints without starting a database.
bun test
bunx tsc --noEmit
bun run lint

# Build the production web application. Next.js downloads the fonts during the build.
bun run build
```

For the production deployment process, see the [release guide](../../docs/deployment.md).
