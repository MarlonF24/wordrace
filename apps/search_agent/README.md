# Find routes between dictionary words

The WordRace web app asks how many moves remain from the player's current
position. The default algorithm tries the cheapest paths first on a saved
copy of the dictionary links. It can search without a trained model.
It also checks PostgreSQL for previously verified answers. If that lookup
fails, the service logs the failure and runs the search.

## Start the API

Install uv and [prepare the compact graph](search/graph/compact/README.md).
The default location is `apps/search_agent/search/graph/compact`. If the
files are elsewhere, set `SEARCH_GRAPH_DIR` to the absolute path of the
directory containing `graph.json`, `nodes.parquet` and `tagged/`.

```bash
# From the repository root, start the API with the default algorithm.
uv run --directory apps --project search_agent python -m search_agent.main serve
```

The commands in this guide start at the repository root. `--directory apps`
makes `apps` the Python working directory. Settings come from the process
environment and `apps/.env` if present. To read the repository's `.env`, add
`--env-file ../.env` before `python`. If you set `SEARCH_GRAPH_DIR`, use a
path the process can read from your computer.

The defaults are `API_HOST=127.0.0.1` and `API_PORT=8000`. Open
[the interactive API](http://127.0.0.1:8000/docs) to send a request.
`GET /health` checks that the process can respond. Try an actual search
to check the data.

## Try both game modes

These examples use the [three-word dictionary](../nextjs_app/README.md#try-a-three-word-dictionary).
The definitions of dog and cat both contain pet. The definition of pet
contains cat and dog. A different dictionary can give different routes.

```bash
# Allow nouns in definitions. Follow the spelling shown in the text.
request='{"start":"dog","target":"cat","constraints":{"lemmatized":false,"available_lexical_fields":["glosses"],"available_pos":["NOUN"]}}'

# Ask for a hint as the web app does. The default mode is Regular.
curl --json "$request" http://127.0.0.1:8000/distance

# In a regular race, follow clicks all the way to cat.
curl --json "$request" http://127.0.0.1:8000/search

# In Collide, follow clicks from both ends until the words match.
curl --json "$request" http://127.0.0.1:8000/collide-search
```

For this example, `/distance` reports two moves. It also tells you whether
search ruled out shorter routes, why it stopped and which graph it used.
See [how to read a search response](api/README.md) for all four outcomes.

The two route endpoints include the same outcome, stopping reason and
graph ID. Here are just the path fields from those responses.

| Endpoint | `start_path` | `target_path` | Move count |
| --- | --- | --- | --- |
| `/search` | dog → pet → cat | Omitted | 2 on one side |
| `/collide-search` | dog → pet | cat → pet | 1 + 1 = 2 |

Change `NOUN` to `VERB`. Neither definition now supplies a legal move.
The default search can exhaust the possibilities and return `unreachable`.
A search that stops early without a route returns `incomplete`. Both
outcomes use **HTTP 200** with a null distance or empty paths.

### What the rules mean

- The API converts both endpoints to lowercase. `Ice Cream` becomes
  `ice cream`. It preserves spaces and punctuation. Empty strings and
  values of other types fail validation. Accepting a spelling as input
  does not guarantee the graph contains it.
- `lemmatized` defaults to true. A click on **eats** then leads to **eat**.
  The setting applies to links. It leaves the supplied endpoints alone.
- `available_lexical_fields` selects dictionary sections. `glosses` means
  definitions. `available_pos` selects parts of speech in the source text.
  Each omitted list allows all its choices. An empty list allows none.
  The same occurrence must satisfy both selections.
- The [graph export](search/graph/export.py) includes only nonempty words
  without whitespace. Except for the fixed target in a regular race, the
  game requires each destination to have a selected section. Search skips
  this check, so a hint can include a move the game would reject.

## Search limits and implementations

`SEARCH_ALGORITHM=uniform_cost` is the production default. Both sides
of a search share `SEARCH_MAX_EXPANSIONS` (500 by default). Reading the
links for one word uses one expansion. `SEARCH_TIMEOUT_SECONDS` defaults
to 2. Timing starts after preparing the readers and scorers. Work between
time checks can run longer. When either limit is reached, the service
returns the cheapest route it found, if any. It may still be possible to
find a shorter route.

- [assembly.py](search/assembly.py) chooses how to explore each side.
  Regular search works forwards from the start and backwards from the
  target. Collide follows outgoing links from both ends.
- [How the algorithm works](search/generalised_search/README.md) follows
  one turn, explains how we decide what to explore next and shows when we
  can safely stop looking for a cheaper route.
- `igraph` uses the raw graph in `search/graph/data` and finds exact routes
  without the expansion and time limits. `learned` needs PostgreSQL and
  the model files described in the [learning guide](search/generalised_search/scoring/heuristic/learned/README.md).
  The release workflow packages the compact graph for uniform-cost search.

### Call the default search from Python

Run this from `apps` with the search project's Python environment.
Use `await` directly if you already have an event loop.

```python
import asyncio
from pathlib import Path

from search_agent.search.assembly import build_array_search
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.generalised_search.link_lookup.array_lookup import ArrayGraph

# Open the saved files once. Both game modes can reuse the same graph.
snapshot = Path("search_agent/search/graph/compact")
graph = ArrayGraph.load_compact(snapshot)
search = build_array_search(graph, max_expansions=500, timeout_seconds=2)

# With no explicit section or part-of-speech filters, allow all of them.
rules = EdgeConstraints(lemmatized=False)
print(asyncio.run(search.regular("dog", "cat", rules)))
print(asyncio.run(search.collide("dog", "cat", rules)))
```

These two functions return a result even when both words cannot be
connected. Check `result.status` before reading a path. The lower-level
`GeneralisedShortestPathSearch.search` returns
[MeetingResult](search/contracts.py) or `None`. Call `assess` if you also
need the reason it stopped.

## Compare search implementations

Run the same list of queries against each selected algorithm. The array
and igraph benchmark options share a compact graph so differences in the
dictionary cannot change the comparison.

Use `regular` for a fixed target and `collide` when both sides can move.
These are also the modes accepted by `/distance`. Save a JSON list as `apps/cases.json`. Give each case a unique identifier.
For example, try both modes with the same words and rules.

```json
[
  {"identifier":"to-cat","start":"dog","target":"cat","mode":"regular","constraints":{"lemmatized":false}},
  {"identifier":"meet","start":"dog","target":"cat","mode":"collide","constraints":{"lemmatized":false}}
]
```

```bash
# Read cases.json and write both reports under results/.
uv run --directory apps --project search_agent python -m search_agent.main benchmark \
  --cases cases.json --output results --algorithm array --algorithm igraph
```

Two cases and two algorithms produce four measurements in
`apps/results/queries.parquet`. Open `apps/results/summary.csv` for a
comparison. Failed queries count towards elapsed time. The report
separates percentiles for all queries together from the mean of the
percentiles calculated separately for each set of rules.

Optional `reference` data can supply an exact answer, identify an
unreachable pair or mark the answer as unknown. The array and igraph
benchmarks calculate exact answers again using the selected graph.

The benchmark can check each returned path and compare its cost to an
independent shortest path. Live database searches can see words outside
the graph, so their reports leave optimality unset. An empty measurement
means the runner did not collect that value. A search that times out can
still contribute the best route it found.

## Train and evaluate an optional model

A model estimates how many moves remain and whether a route exists.
Search uses these estimates to choose which paths to explore. The
[learning guide](search/generalised_search/scoring/heuristic/learned/README.md)
explains the inputs, evaluation reports and deployment requirements.
See [features/schema.py](search/generalised_search/scoring/heuristic/learned/features/schema.py)
for the current input columns. Models can also use graph measurements.

### Generate, train, and evaluate

First prepare the graph, word vectors and background measurements described
in [the generator settings](search/generalised_search/scoring/heuristic/learned/data/route_examples.py).
The generator reserves combinations of sections and parts of speech for
later evaluation. It keeps both word forms and all directions for each
reserved combination out of training.

The generator works backwards from each target through allowed links.
Each step costs one move, so the first visit to a word gives its minimum
move count. A label of `-1` means the word cannot reach that target.

To resume interrupted generation, keep the same files and settings. The
generator compares the saved `inputs.json` with the current inputs,
including the source of `route_examples.py` and `features/graph/lookup.py`.
Even a documentation edit in those two files changes the recorded hash.
For a new experiment use a new output directory.

The first command lists options. It does not create data. The second trains
on a dataset already generated under `apps/generated` and needs a new
`apps/runs/baseline` directory.

```bash
# Inspect generation inputs and run a baseline fit on a generated training dataset.
uv run --directory apps --project search_agent python -m search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples --help
uv run --directory apps --project search_agent python -m search_agent.search.generalised_search.scoring.heuristic.learned.training.runner \
  --mode train --data.path generated/training/dataset.pt \
  --data.examples-path generated/training/examples.pt --output-dir runs/baseline
```

Dataset/model schemas include the direction feature after the POS mask. Current
versions are dataset 3, neural artifact 5, tree artifact 4, and serving manifest 3.
Earlier assets require their frozen source; the runtime rejects them explicitly.

### Decide what to hold out

The default `--data.split-by target` tests how well predictions work for
target words withheld from training. Sources may still recur. When the
dataset supplies word IDs, they identify each word. Otherwise identical
vectors stay together, even if they represent different words.

| Split | What stays together |
| --- | --- |
| `target` or `source` | All rows with the same word at the selected end. |
| `configuration` | All rows with the same word form, sections, parts of speech and direction. |
| `row` | Each row is assigned separately. Both endpoints and rules can recur. |

With IDs, the loader also checks for equivalent questions. For example,
asking for the distance from A to B forwards is equivalent to asking
from B to A backwards under the same rules. If both occur in different
partitions, keep the test examples first, then validation, then training.

The default 80/10/10 split divides groups. Row counts can differ. At least
one group is reserved for each partition. Validation needs reachable
examples. Set `--data.split-seed` separately from `--training.seed` to
compare different initial models on the same split.

### Read the scores

The model answers two questions. Each has a different group of examples.

- **Can we get there?** Count every pair. A predicted probability of at
  least 50% counts as reachable. Precision tells you how many predicted
  routes actually exist. Recall tells you how many connected pairs the
  model recognized. Specificity measures the fraction of unreachable
  pairs it correctly rejected.
- **How many moves will it take?** Count only pairs with a route. Mean
  absolute error (MAE) measures how far predictions miss in either
  direction. Predicting five moves for a three-move route contributes
  two. `cost_group_mae` gives each observed distance group equal weight
  so common short routes cannot hide large errors on rare long ones.
  Distances 0 through 15 have individual groups. Longer routes share one.

The runner combines batches before reporting scores. Distance statistics,
including the standard deviation of prediction errors, are undefined
without reachable pairs. R² also needs at least two reachable pairs.
Undefined numbers appear as `null` in JSON. Choose the checkpoint with
the lowest validation MAE. Reserve test results for final assessment.

### Resume a run or use its results

Each run saves the settings, dataset hashes, input width, split indices,
CSV metrics and Lightning checkpoints. Keep the details of how the word
vectors were generated too. A file hash can confirm you have the same
data but cannot tell you how to recreate it.

To continue from an epoch boundary, pass `--checkpoint` with the path to
`checkpoints/last.ckpt`. It restores the optimizer, learning rate schedule
and shuffle order. Keep the same data, split, training batch size and
training settings. Changing the number of epochs changes the learning
rate schedule and requires a new run. Evaluation can use a different
device or batch size.

After training, the runner evaluates the best validation checkpoint
and writes `validation_metrics.json`. With `--test-after-fit`, it writes
`test_metrics.json` instead. Screening queues reject this flag. For a
separate test run, pass `--mode evaluate --checkpoint PATH` with matching
settings. Keep `candidate_model.pt` with `identity.json` so you can check
the model's expected inputs.

To test a trained release on the production CPU without changing the site,
follow [Check or deploy a trained model](../../docs/deployment.md#check-or-deploy-a-trained-model).

Training does not switch the API to the new model. For learned search,
`SEARCH_MODEL_PATH` points to a JSON file that lists the model, its inputs
and the search settings for each mode. [build_learned_search](search/assembly.py)
reads that file once. `LearnedCostPredictor.load` checks the model and its
files before `PredictedCostHeuristic` uses the resulting predictor to rank possible next words.

The [feature ablation notebook](search/generalised_search/scoring/heuristic/learned/notebooks/feature_ablation.ipynb)
sets groups of inputs to zero and measures how much predictions change
on validation examples. An all-zero input can be unrealistic. Before
removing a group, retrain without it and test actual searches in both
game modes.

### Generate language embeddings

Run the optional Sentence Transformers seeder against an **offline database with
an empty `search.embeddings` table** and the dictionary vocabulary already loaded:

```bash
# Encode vocabulary in GPU batches and COPY vectors into PostgreSQL in bounded chunks.
uv run --directory apps --project search_agent --extra embeddings \
  python -m search_agent.db.search.seed_embeddings --device cuda --batch-size 512
```

Set `DB_HOST`, `DB_NAME` and the other database variables in the shell first. Use `--device cpu` without a GPU. `--model-id`, `--revision`,
`--max-sequence-length` and `--chunk-size` configure generation. The model must
produce the 384 values required by the current database schema. Sentence Transformers
handles tokenization, saved pooling rules and normalized float32 output.

The script records the exact model revision. It encodes each nonempty vocabulary
key, including multiword terms, without its definition. It loads the vectors
into PostgreSQL with COPY and rebuilds the vector index once. Database writes commit together, with generation metadata stored as a
table comment. It also writes `embedding-generation.json` after commit. Publish this
JSON alongside data-only dumps, which omit table comments. It records settings,
package versions, model modules, timestamps and the number of generated vectors.
The script refuses to mix new vectors into a populated table.

The removed NPU exporter at `ec2a610^` used
`sentence-transformers/all-MiniLM-L6-v2`, a six-token limit, and normalized vectors.
The repository does not establish which revision and settings produced the later
GPU-seeded database. The new script defaults to a 256-token limit. Regeneration
creates a new embedding dataset that needs validation with any model using language
features.

For database dumps and publishing the graph, see [deployment](../../docs/deployment.md).

## Explore the dictionary network

Open `search/network_analysis/network_analysis.ipynb` using the development Python kernel. It
reads local Parquets without querying PostgreSQL and compares regular/collide,
gloss/all-field, and raw/lemma profiles. The notebook covers directed degree
distributions, isolates and sinks, weak/strong components, reciprocity, degree
assortativity, sampled regular/collide distances, and high-degree words. Optional
bounded-neighborhood experiments cover clustering, Leiden communities,
count-matched and degree-preserving null models, and Laplacian spectra.

Parallel lexical relations are collapsed after filtering, and self-links are
removed. Every exported vertex remains in component denominators. The notebook
also partitions vertices into the largest strong component, vertices that can
reach it, vertices reachable from it, and vertices in neither group. The last
group can include weakly connected tendrils as well as disconnected vertices.

Route comparisons reuse the same distinct endpoint pairs across profiles.
Uniform sampling includes every exported vertex. Eligible sampling conditions
on starts with outgoing moves and targets with incoming moves in a reference
profile; it does not guarantee reachability. Neither sample represents human
word choices. Loading, structure measurement, and route sampling have separate
timings. Undirected local projections and BFS neighborhood
samples are explicitly labeled; neither describes global directed reachability.
Expensive community, null-model, and spectral experiments are opt-in. The saved
graph vocabulary and links can differ from live game displayability checks.

## Update Python types after a database change

The web app defines the game tables and dictionary fields. For example,
[GAME_MODE_VALUES](../nextjs_app/src/lib/game-modes.ts) determines which
values PostgreSQL accepts for a game's mode. Search uses the Python
`GameMode` that we generate from that database. The API also publishes
the values so the web app can send typed requests.

First [apply the web migrations](../nextjs_app/README.md) to a development
database. Check that the repository's `.env` points to that database.
The script runs the file as shell code, so use a trusted file.

From the repository root, regenerate both SQLAlchemy modules. **This
replaces their contents.** Make corrections in the schema or generator
before running it again.

```bash
bash apps/search_agent/scripts/generate_db_schemas.sh
```

Review `apps/search_agent/db/generated/public.py` for changes to the game
tables and `dictionary.py` for dictionary changes. The filenames stay the
same even when `DATA_SCHEMA` or `DICT_SCHEMA` selects a different schema.

If the API's requests or responses changed, [restart the API](#start-the-api)
with the new code. With the API listening on the default port 8000, run
the following in a second terminal from the repository root.

```bash
cd apps/nextjs_app
# Read /openapi.json from the running API and replace the generated client.
bun run search:generate-client
```

Review the changes under `src/api-clients/search_agent`. Include the
regenerated files with the source change so callers get the same types.

## Check a change

From the repository root, run the search and deployment tests together.

```bash
uv run --directory apps --project search_agent python -m pytest search_agent/tests ../scripts/tests
apps/search_agent/.venv/bin/ruff check apps/search_agent scripts
```

Run Python commands as modules with `python -m search_agent...` from
`apps` so package imports resolve. Use relative imports up to three
levels within a component. Use the full package name when crossing
components, such as a learned scorer importing graph types.

### Python formatting

Ruff is installed by the project's development dependencies. From the repository
root, format the Python application, notebooks and deployment scripts together:

```bash
# Apply the project's Python formatting rules in one pass.
apps/search_agent/.venv/bin/ruff format apps/search_agent scripts

# Check formatting without modifying files.
apps/search_agent/.venv/bin/ruff format --check apps/search_agent scripts
```

## Keep solution paths private

Keep the Python API on the internal network. Caddy exposes Next.js to
players. If you expose Python directly, anyone who can reach the API can
request the solution paths. The [API guide](api/README.md) explains what
each endpoint returns. See the [database guide](db/search/README.md) to
manage saved results and word vectors.
