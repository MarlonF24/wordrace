# Build the graph for route hints

The default search API reads a saved copy of the dictionary links. Rebuild
it after changing the dictionary. If you have a complete copy already, skip
to [start the API](../../../README.md#start-the-api).

A **raw export** lists words and links. The **compact graph** groups those
links so the service can quickly answer both “Where can I go from dog?” and
“Which words lead to cat?” One copy works for all combinations of sections,
parts of speech and word forms.

## Export the links from PostgreSQL

Start with a [processed dictionary](../../../../nextjs_app/src/lib/db/dictionary/README.md).
Run `sync-vocabulary` after rebuilding it. Otherwise a new word can be missing
from the export even when you can open it in the game.

Install uv and configure PostgreSQL access in the repository's `.env`.
The export uses a database connection that expects the PostgreSQL `vector`
type, even when there are no word vectors. If you have only run the web
app's migrations, run the search service's migrations from the repository
root before exporting. They enable pgvector and create the embeddings table.
The server must have pgvector installed and your database account must
be able to enable it.

```bash
uv run --directory apps --project search_agent --env-file ../.env \
  alembic -c search_agent/alembic.ini upgrade head
```

Run these commands in the same shell from the repository root. Each run
uses a new directory so you can keep serving the previous graph. Allow
disk space for a temporary CSV copy of the links.

```bash
# Use host connection settings and keep the new files together.
build_dir=$(mktemp -d)
echo "Building in $build_dir"
uv run --directory apps --project search_agent --env-file ../.env \
  python -m search_agent.search.graph.export export --output-dir "$build_dir/raw"
```

Check the reported word and link counts. The export numbers nonempty keys
without whitespace in `dictionary.words`, including words with no links.
It keeps a link from `dictionary.all_links` only when both words have IDs.
The files are `nodes.parquet`, `edges.parquet` and `graph.json`.

## Prepare and check the compact graph

If you already have a raw export, use its directory in place of
`"$build_dir/raw"` and choose a new output directory. This step works offline.

```bash
# Build the two directions and record which export supplied the word IDs.
uv run --directory apps --project search_agent \
  python -m search_agent.search.graph.export compact "$build_dir/raw" "$build_dir/compact"
```

To start both apps, return to [Run the game with route hints](../../../../../README.md#run-the-game-with-route-hints).
To test the search service on its own, run the following command.

```bash
# Load the completed graph in the API. Leave this terminal running while you try a search.
SEARCH_GRAPH_DIR="$build_dir/compact" SEARCH_ALGORITHM=uniform_cost \
  uv run --directory apps --project search_agent python -m search_agent.main serve
```

Try the [sample searches](../../../README.md#try-both-game-modes). With the
three-word dictionary, check for two moves in each mode. A health check
alone does not exercise a search.

## Keep the files together

Each graph assigns its own numbers to words. Two exports with the same word
count can disagree about which word is number 42. The API checks that the
word list and the link tables describe the same export.

| File in the compact directory | What the API uses it for |
| --- | --- |
| `nodes.parquet` | Find the word for an ID and the ID for a word. |
| `graph.json` | Identify the original word and link files and the order of the labels. |
| `tagged/layout.json` | Check which graph the arrays describe. |
| `tagged/in_*.npy` and `tagged/out_*.npy` | Each direction has three arrays. `offsets` locates a word's links, `neighbours` gives the other word IDs and `tags` records which rules allow each link. |

Move the complete build out of temporary storage before relying on it.
For local Docker builds, place the contents of the compact directory
beside this README. Move any previous graph out first. Keep this README
in place. Git ignores the generated files. For deployment, follow the
[release guide](../../../../../docs/deployment.md#publish-releases).

If a build stops halfway, start again in an empty directory. Both commands
refuse to overwrite existing files.
