# WordRace

Start with a word, open its dictionary entry and click a word in the text to move
to the next entry. The player who starts the game chooses which sections can
supply moves, such as definitions, examples or synonyms.

- **Normal** — Follow links from the start word until you reach the target.
- **Collide** — Move from either end. Finish when both sides show the same word.

For example, suppose the definitions of both “dog” and “cat” contain “animal”.
In Collide you could click “animal” once on each side and finish in two moves.
In a normal race from “dog” to “cat”, you would still need a link from “animal”
to “cat”, or another path that eventually reaches “cat”.

## Where to start

| I want to… | Start here |
| --- | --- |
| Play a local race with a small dictionary | [Run the web application](apps/nextjs_app/README.md) |
| Follow a click from the page to the server | [Game pages and actions](apps/nextjs_app/src/app/README.md) |
| Understand what gets saved for each player | [Game and dictionary tables](apps/nextjs_app/src/lib/db/README.md) |
| Import entries or change how dictionary text becomes links | [Dictionary processing](apps/nextjs_app/src/lib/db/dictionary/README.md) |
| Run the search service or understand a route hint | [Search API and algorithms](apps/search_agent/README.md) |
| Prepare the files the search service reads | [Build a compact graph](apps/search_agent/search/graph/compact/README.md) |
| Train a model or interpret an experiment | [Learning to guide search](apps/search_agent/search/generalised_search/scoring/heuristic/learned/README.md) |
| Publish data, migrate a database or deploy a service | [Deployment guide](docs/deployment.md) |

## What happens when you click a word

Suppose a definition says “She eats fruit.” The button shows **eats**.
If the game uses base forms, the server looks up **eat** when you click it.
Otherwise it looks up **eats**. The base form of a word is called its *lemma*.

1. The dictionary importer turns text into a list of words and literal strings.
   A word can look like `{ word: "eats", lemma: "eat", pos: "VERB" }`.
   Spaces and punctuation remain strings so the page can reproduce the sentence.
2. The page shows the selected sections and makes a word clickable if its part
   of speech is allowed. The tag describes how the word is used in this sentence.
   A different label from Wiktionary describes the dictionary entry as a whole.
3. The web server reads the player's ID from a cookie and checks the game rules.
   If the destination exists and contains a selected section, it appends the
   word to that player's history. The initial words count as zero moves.
4. PostgreSQL compares the latest word on each side and calculates the move count
   and elapsed time. In a normal race, the target side keeps its original word.

## How hints work

The Next.js application runs the game. With hints enabled, it asks the Python
search service how many moves a route from the player's current position takes.
The browser contacts Next.js, which retrieves the words and rules for this player.

The default search service reads a saved **graph**. Each word is a point in the
graph and each possible move is a one-way link. The service filters links using
the current game rules. It can stop before it finds the shortest route or before
it finds any route. The game still works if the search service is offline.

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

## Containers

If you want the complete local stack, first configure `.env` and supply the
[compact graph](apps/search_agent/search/graph/compact/README.md). Local builds
copy these files from disk. From the repository root run the following commands.

```bash
# Validate configuration without printing resolved credentials.
docker compose config --quiet
docker compose up --build
```

PostgreSQL starts first. The web migrations create the dictionary and game
tables. The web application and search migrations can then start. The search
API waits for its own migrations. A fresh database still needs
[dictionary data](apps/nextjs_app/src/lib/db/dictionary/README.md).

## Production deployment

Caddy serves the web application. Next.js contacts the search API over the
private Compose network. Each application has its own release workflow.
See [production deployment](docs/deployment.md#production-deployment) for
configuration, downtime during migrations and the order for the first deployment.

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
