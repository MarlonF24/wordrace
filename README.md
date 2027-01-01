# WordRace

**Can you get from dog to cat in two clicks?** WordRace turns English
Wiktionary into a game. Pick two words, then click words in the dictionary
to get from one to the other in as few moves as possible.

[Play locally](apps/nextjs_app/README.md) · [How to play](#how-to-play) ·
[How it works](#what-happens-when-you-click-a-word) · [Developer guides](#where-to-start)

![WordRace start screen showing a two-click route from vampire through bat to baseball](docs/images/wordrace.png)

## How to play

Click an underlined word to open its entry. Each click costs one move.
The same pair of words gives you two different puzzles.

- **Regular** — Start at **dog** and try to reach **cat**. If the definition
  of *dog* mentions *pet*, and *pet* mentions *cat*, you can win in two clicks.
- **Collide** — Start with both entries open. Move on either side until
  the two words match. In the example below, both definitions mention *pet*.
  Click it once on each side to win. You never need a link from *pet* to *cat*.
  Some words, including pronouns, stay visible but you can't click them in Collide.

![A Collide race with sample entries for dog and cat. Both definitions contain the clickable word pet.](docs/images/collide.png)

In **Game options**, try adding synonyms or examples to open up new routes.
You can also turn on hints to see how close you might be to the finish.

## Try it locally

The [local setup guide](apps/nextjs_app/README.md) includes a three-word
dictionary for both puzzles above. You need Bun and PostgreSQL. You can
play without downloading the full dictionary or running the search service.

## Where to start

The **Next.js** app uses **TypeScript** to turn dictionary text into playable
links. **PostgreSQL** stores the entries, game rules and moves. For hints,
a separate **Python** service built with **FastAPI** searches for a route
using the rules you chose.

| I want to… | Start here |
| --- | --- |
| Play a local race with a small dictionary | [Run the web application](apps/nextjs_app/README.md) |
| Follow a click from the page to the server | [Game pages and actions](apps/nextjs_app/src/app/README.md) |
| Understand what gets saved for each player | [Game and dictionary tables](apps/nextjs_app/src/lib/db/README.md) |
| Browse saved games, verify distances or run the game history worker | [Explore records and saved games](docs/exploration.md) |
| Import entries or change how dictionary text becomes links | [Dictionary processing](apps/nextjs_app/src/lib/db/dictionary/README.md) |
| Run the search service or understand a route hint | [Search API and algorithms](apps/search_agent/README.md) |
| Prepare the files the search service reads | [Build a compact graph](apps/search_agent/search/graph/compact/README.md) |
| Train a model or interpret an experiment | [Learning to guide search](apps/search_agent/search/generalised_search/scoring/heuristic/learned/README.md) |
| Publish data, migrate a database or deploy a service | [Deployment guide](docs/deployment.md) |
| Check race activity, search speed, cache hits or pending game analyses | [Monitoring guide](docs/monitoring.md) |

## What happens when you click a word

Suppose a definition says “She eats fruit.” The button shows **eats**.
If the game uses lemmas, the server looks up **eat** when you click it.
Otherwise it looks up **eats**. A *lemma* is a word's dictionary form,
sometimes called its base form, such as **eat** for **eats**.

1. The dictionary importer turns text into a list of words and literal strings.
   A word can look like `{ word: "eats", lemma: "eat", pos: "VERB" }`.
   Spaces and punctuation remain strings so the page can reproduce the sentence.
2. The page shows the selected sections and makes a word clickable if its part
   of speech is allowed. The tag describes how the word is used in this sentence.
   A different label from Wiktionary describes the dictionary entry as a whole.
3. The web server reads the player's ID from a cookie and checks the game rules.
   The destination must exist and have a selected section, with one exception.
   In Regular the target only needs to exist because reaching it ends the race.
   The server saves each successful move. The initial words cost no moves.
4. PostgreSQL compares the latest word on each side and calculates the move count
   and elapsed time. In a regular race, the target side keeps its original word.

## How hints work

The Next.js application runs the game. With hints enabled, it asks the Python
search service how many moves a route from the player's current position takes.
The browser contacts Next.js, which retrieves the words and rules for this player.

The default search service reads a saved **graph**. Each word is a point in the
graph and each possible move is a one-way link. The service filters links using
the current game rules. It can stop before it finds the shortest route or before
it finds any route. The game still works if the search service is offline.

The web app asks for the **number of moves**. Search keeps the solution
paths private. A route of five moves tells you the target is at most five
moves away on that graph. To show five as the verified minimum, search
must also rule out shorter routes and the site must confirm that the graph
matches the dictionary used for play.

## Environment

[.env.example](.env.example) lists settings for both applications. Use a private
`.env` for local development. Compose reads it at the repository root. When
starting an application directly, check its working directory and use paths
that exist on the host. For example, `/app/search_agent/...` is a container path.

The web server validates settings in [settings.ts](apps/nextjs_app/src/settings.ts).
The Python service reads [environment.py](apps/search_agent/environment.py).
`ML_SEARCH_TIMEOUT_SECONDS` limits how long the web server waits for a hint.
`SEARCH_TIMEOUT_SECONDS` limits the search itself. Time spent preparing the
search can make the complete request take longer.

### Which setting should I change?

| Task | Setting |
| --- | --- |
| Connect a host application to PostgreSQL | `DB_HOST` and `DB_PORT`. Compose publishes the database on `DB_HOST_PORT` at the host's loopback address. |
| Locate the dictionary and game tables | `DICT_SCHEMA` and `DATA_SCHEMA`. The migrations use `dictionary` and `public` respectively. |
| Select the raw dictionary file | `SEED_DATA_PATH`. Use an absolute path when switching working directories. |
| Point the web server at the hint service | `SEARCH_AGENT_URL`. The local Compose stack publishes `SEARCH_AGENT_PORT`, by default 8000. |
| Keep the anonymous player ID between visits | `PLAYER_COOKIE_MAX_AGE_DAYS`, by default 400. The cookie contains the ID. The database holds the moves. |
| Limit the graph copies kept by igraph | `MAX_FILTERED_GRAPH_CACHE_SIZE`, by default 4. Each copy holds the links allowed by one set of rules. |

## Run the game with route hints

**Upgrading a database from before race records clears saved games and
moves once.** Back them up before running migrations if you want to keep
a copy. The dictionary and player IDs remain in place.

Choose `make dev` to run the apps on your computer or `make docker-dev` to
run them in containers. Both apply database migrations and start the web app
and search API. Neither imports dictionary entries. For a first run, follow the
[local setup guide](apps/nextjs_app/README.md) through the sample import,
then [build the search graph](apps/search_agent/search/graph/compact/README.md)
from that dictionary. Run the command you choose from the repository root.

### Run both apps on your computer

Install the web dependencies with Bun as shown in the setup guide. You also
need uv and a running PostgreSQL server with pgvector installed. Check
`DB_HOST`, `DB_PORT` and `DB_NAME` in `.env` before running migrations.
If you started PostgreSQL with Compose, set `DB_HOST=127.0.0.1` and set
`DB_PORT` to the published `DB_HOST_PORT`. Both commands then use
**the same database**.

```bash
# In the shell where you built the graph, use it for this run only.
SEARCH_GRAPH_DIR="$build_dir/compact" make dev
```

If the graph is already in `apps/search_agent/search/graph/compact/`, leave
`SEARCH_GRAPH_DIR` unset and run `make dev`.

### Run both apps and PostgreSQL in Docker

The Docker build reads the graph from `apps/search_agent/search/graph/compact/`.
Place `graph.json`, `nodes.parquet` and `tagged/` from the same export there
before building. Leave `SEARCH_GRAPH_DIR` unset so Compose uses the path
inside the image. A path on your computer won't be available in the container.

```bash
make docker-dev
```

Open [Grafana](http://127.0.0.1:3001/) to see the [WordRace dashboard](docs/monitoring.md).
Compose stores the database in `postgres_data` and the dashboard's history in
`prometheus_data`. Rebuilding images or running `docker compose down` preserves
both volumes. **Adding `-v` to `docker compose down` deletes both volumes and their data.**

With either command, the default addresses are [localhost:3000](http://localhost:3000)
for the game and [localhost:8000/docs](http://localhost:8000/docs) for the API.
Try the [sample searches](apps/search_agent/README.md#try-both-game-modes)
to check that the API can read the graph.

## Production deployment

Caddy serves the web application. Next.js contacts the search API over the
private Compose network. Each application has its own release workflow.
See [production deployment](docs/deployment.md#production-deployment) for
configuration, downtime during migrations and the order for the first deployment.

## Credits and data sources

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
