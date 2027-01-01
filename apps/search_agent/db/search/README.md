# How search saves routes and word vectors

A hint and a race review can ask the same question. How many moves does
it take to get from “dog” to “cat” under these rules? Once search proves
the minimum, it saves the answer in PostgreSQL so the next request can
reuse it. The `search` schema also holds the word vectors some models use
to estimate how close two words are. Neither table stores players or games.

To see how often a request uses a saved answer, follow
[Check search and game history activity](../../../../docs/deployment.md#check-search-and-game-history-activity).
Counting saved rows tells you how many answers exist. One row can serve
many requests.

## Reuse a search result

Search can reuse an answer only when it can identify the dictionary links
it searched. The API checks the version it loaded at startup. Algorithms
that cannot supply that version skip the cache.

[cache_key](result_cache.py) combines the following information into one ID.

- The two words in order. A click from “dog” to “pet” does not guarantee
  that you can click from “pet” to “dog”.
- The mode, the word form setting and the allowed dictionary sections and
  parts of speech. Sorting the selections makes their order irrelevant.
- The dictionary version and `CACHE_FORMAT_VERSION`. Increase the latter if
  the meaning of the rules changes while the dictionary files stay the same.

Time limits can differ between a hint and a race review. Once we know the
minimum, allowing more time cannot change it.

The API saves a result only when it knows the minimum (`exact`) or has
ruled out a route (`unreachable`). It still returns a possible route
(`route_found`) or an unfinished search (`incomplete`) to the current caller.
It does not save guesses for other words it visited along the way.

The cache keeps the paths so the internal route endpoints can return them.
The web app calls `/distance` and receives the count and how to interpret it.
See the [API guide](../../api/README.md) for all four outcomes.

## Diagnose a repeated search

Check the API log for `source=cache` or `source=solver`. If a row is missing,
malformed or describes different words, the API runs search again. A new
confirmed answer replaces a damaged row. If PostgreSQL refuses the connection,
the API logs the failure and can still answer the request using the graph
in memory.

Two simultaneous requests can both start searching before either saves its
answer. There is one row per ID. The API waits for each write to commit or
fail before returning the answer.

| File | What to look for |
| --- | --- |
| [schema.py](schema.py) | The saved result table and the base class Alembic uses to find both tables. |
| [result_cache.py](result_cache.py) | How search identifies, reads and saves an answer. |
| [embedding_schema.py](embedding_schema.py) | How PostgreSQL stores and indexes the vector for each word. |
| [embedding_queries.py](embedding_queries.py) | How to read word vectors and calculate an average from a sample. |
| [seed_embeddings.py](seed_embeddings.py) | How to generate and insert vectors into an empty table in one transaction. |

## Apply or reverse the migration

Stop the search API and game history worker before upgrading their database schema.
Run the following command from the repository’s `apps` directory.

```sh
# Move the existing embedding table and create a table for reusable answers.
uv run --project search_agent --env-file ../.env alembic -c search_agent/alembic.ini upgrade head
```

Revision `f614d710c912` moves `ml.embeddings` to `search.embeddings` using `SET SCHEMA`.
PostgreSQL keeps the rows, foreign keys and index without copying the vectors.
Alembic continues recording applied revisions in `ml.alembic_version` so existing installations keep
their revision history. The `ml` schema no longer holds application tables.

To deploy the previous code, stop these processes first. Downgrading this revision
**discards saved search results** and moves embeddings back to `ml`.

```sh
# Restore the embedding namespace expected by the previous code.
uv run --project search_agent --env-file ../.env alembic -c search_agent/alembic.ini downgrade ceed1a3937b0
```

Restart the code matching that revision. Search can calculate the answers again.
Both commands leave player histories and dictionary entries unchanged.
