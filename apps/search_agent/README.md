# WordRace Search Agent

Search services for the WordRace dictionary graph. The API defaults to `SEARCH_ALGORITHM=uniform_cost`, which traverses saved graph arrays without database queries.

## Running the API

The server reads `API_HOST` and `API_PORT`; local defaults are `127.0.0.1:8000`.

```bash
uv run --directory apps --project search_agent python -m search_agent.main serve
```

`GET /health` is reserved for process/container readiness checks.

## Python formatting

Ruff is installed by the project's development dependencies. From the repository
root, format the Python application, notebooks and deployment scripts together:

```bash
# Apply the project's Python formatting rules in one pass.
apps/search_agent/.venv/bin/ruff format apps/search_agent scripts

# Check formatting without modifying files.
apps/search_agent/.venv/bin/ruff format --check apps/search_agent scripts
```

## Search with saved adjacency arrays

`ArrayGraph` supplies incoming and outgoing links from one memory-mapped snapshot.
Each reader filters relation labels for the request's word form, field and POS.

```python
from pathlib import Path

from search_agent.search import ArrayGraph, GeneralisedShortestPathSearch, MeetingResult
from search_agent.search.assembly import convert_search_result

# The deployment supplies both graph directions and knows how to join their paths.
snapshot = Path("/path/to/serving-bundle")
graph = ArrayGraph.load(snapshot / "nodes.parquet", snapshot / "tables/tagged")
traversal = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
    graph.outgoing,
    graph.incoming,
    outgoing_work=graph.outgoing.estimate_work,
    incoming_work=graph.incoming.estimate_work,
)
regular_search = convert_search_result(traversal.search, MeetingResult.regular_result)
```

Call `await regular_search(start, target, constraints)` for a regular API result.
`traversal.search(...)` returns neutral `MeetingResult` paths and total cost.
The algorithm does not decide how its readers' directions relate to the game.
Assembly uses `regular_result()` when the target path follows predecessors, and
`collide_result()` when both paths follow outgoing links. Igraph's methods already
return API results and can be passed directly as search callables.

The `one_way()`, `directed()`, `collide()` and `bidirectional_uniform_cost()`
constructors configure the same traversal. One-way search expands only the start
queue and keeps the target as a discovered meeting node. Uniform-cost search orders
paths by accumulated edge cost. Breadth-first scoring orders by move count instead.
A complete-frontier batch (`batch_size=None`) is supported, as are bounded batches.
No layer-specific setting is required.

`max_expansions` is shared across both lanes. `timeout_seconds` is cooperative and
starts after reader/scorer preparation. `max_solutions` limits the number of
strictly improving solutions published by the search. None allows all improvements
within the resource limits. A finite solution limit can return a longer route.
Even uniform-cost bidirectional search can discover a long meeting first, so its
cost bounds must exclude improvements before optimality is established. The
forward/reverse constructor uses the two pending score bounds plus the minimum
edge cost. This is safe because every shared discovered word is checked for a
meeting immediately. Collide uses the weaker minimum of the two lane bounds,
since its paths may meet words already explored by the other lane.

The scorer declares two separate guarantees. `is_path_cost_lower_bound` bounds
that lane's accumulated path cost and can be used with either reader direction.
`is_goal_cost_lower_bound` bounds the complete route to the supplied fixed goal
and is used by one-way search. An admissible heuristic to the other root need not
bound the cost of a Collide meeting.

`stop_when_either_lane_exhausted` refers to empty expansion queues, independently
of the shared budget. Forward/reverse searches can finish when either complete
reachable side is exhausted. Collide can continue from one side toward words
already discovered by the exhausted side. Queue trimming prevents treating a
partially explored side as complete.

`search.adjacency.prepare_tagged_edges` creates the shared format from exported
edges. Node and edge files must belong to one export. Vocabulary remains the
snapshot's vocabulary, including its existing single-token restrictions. The API's
configured algorithm selection is unchanged.

## Runtime Artifacts

### Generating language embeddings

Run the optional Sentence Transformers seeder against an **offline database with
an empty `ml.embeddings` table** and the dictionary vocabulary already loaded:

```bash
# Encode vocabulary in GPU batches and COPY vectors into PostgreSQL in bounded chunks.
uv run --directory apps --project search_agent --extra embeddings \
  python -m search_agent.db.ML.seed_embeddings --device cuda --batch-size 512
```

Normal `DB_HOST`, `DB_NAME`, and other database environment settings select the
destination. Use `--device cpu` without a GPU. `--model-id`, `--revision`,
`--max-sequence-length` and `--chunk-size` configure generation. The model must
produce the 384 values required by the current database schema. Sentence Transformers
handles tokenization, saved pooling rules and normalized float32 output.

The script resolves the Hub revision to an exact commit, generates single-token
dictionary words without definitions, uses PostgreSQL COPY, and rebuilds the vector
index once. Database writes commit together, with generation metadata stored as a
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

The production image includes a pinned compact graph under `search/graph/compact`.
It contains `nodes.parquet`, `tagged/layout.json`, and six NumPy arrays for incoming
and outgoing neighbours, offsets, and relation labels. Rules select allowed labels
per request, so arbitrary field/POS combinations and both word-form settings share
one snapshot. Containers build no filtered graphs and perform no traversal DB queries.

Regular games use bidirectional uniform-cost search. Collide follows outgoing links
from both endpoints to find a common word. Both use a shared limit of 500 expanded
words and a cooperative 2-second traversal timeout, configured with
`SEARCH_MAX_EXPANSIONS` and `SEARCH_TIMEOUT_SECONDS`. The cheapest discovered answer
is returned when a budget expires. Automatic bounds can prove optimality earlier.
`max_solutions=None` allows all strictly improving answers until these stopping rules.

The current snapshot covers nonempty single-token dictionary keys. Re-export it when
dictionary links change. `SEARCH_GRAPH_DIR` selects its directory. Alternative
`igraph` and `learned` configurations require their own separately supplied graph
or model artifacts. The production workflow packages the uniform-cost graph only.

Database embeddings and the processed dictionary live in PostgreSQL rather than the image. Export their runtime tables from any reachable PostgreSQL instance using portable custom-format dumps:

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

Use the libpq `postgresql://` scheme rather than a SQLAlchemy driver scheme such as `postgresql+asyncpg://`. Percent-encode reserved characters in URI credentials.

Upload the prepared compact directory to the Dataset repository:

```bash
# Upload the node map and both adjacency directions as one snapshot.
uvx --from huggingface-hub hf upload OWNER/wordrace-data \
  apps/search_agent/search/graph/compact graph/compact --repo-type dataset
```

Set GitHub production variables `SEARCH_GRAPH_REPOSITORY` and
`SEARCH_GRAPH_REVISION` to this Dataset repository and its full commit ID.
The workflow downloads explicit filenames and fails on missing files.
`HF_TOKEN` needs read access to that dataset during the build. No model repository
is required. Database dumps remain separate PostgreSQL bootstrap inputs.

uv installs the locked Python environment inside the image with `uv sync`. `uv build` is not used because it produces Python distribution archives rather than deployable OCI images, and this service is not published as a Python library.

## Search API

`POST /search` and `POST /collide-search` accept the same typed request:

```json
{
    "start": "dog",
    "target": "cat",
    "constraints": {
        "lemmatized": true,
        "available_lexical_fields": ["glosses", "synonyms"],
        "available_pos": ["NOUN", "VERB"]
    }
}
```

Regular search returns one complete directed path:

```json
{
    "start_path": ["dog", "animal", "cat"]
}
```

Collide search returns two complete outgoing paths whose final word is the same:

```json
{
    "start_path": ["dog", "animal"],
    "target_path": ["cat", "animal"]
}
```

A valid request with no legal path returns HTTP 404. Operational failures remain
service errors. Link counts are derived from the returned paths rather than
duplicated in the response.

`LookupWord` in `search/contracts.py` defines word normalization for requests and
public search methods. Pydantic converts nonempty strings to lowercase. For
example, `"Ice Cream"` becomes `"ice cream"`. Spaces and punctuation remain
unchanged. This conversion neither derives a base form nor checks dictionary
membership. Empty or non-string endpoints are rejected before search begins.

Validation settings belong to each boundary rather than a global switch. Word
conversion applies specifically to `LookupWord` fields, so case-sensitive values
such as the `"NOUN"` POS tag retain their spelling. Internal readers and scorers
receive normalized keys and avoid repeated call validation during traversal.

Both endpoints use `SEARCH_ALGORITHM`. The production default is `uniform_cost`
with the saved graph and resource limits described above.

## Search Model

| Term            | Meaning                                                                                                                     |
| --------------- | --------------------------------------------------------------------------------------------------------------------------- |
| **Search Edge** | A directed transition whose finite cost is at least `MIN_EDGE_COST`. Database dictionary links use the minimum cost, `1.0`. |
| **Search Node** | The best path version currently known for a word, containing accumulated cost, link depth, and a parent reference.          |
| **Frontier**    | One lane's discovered best paths together with its **Open Set**.                                                            |
| **Open Set**    | The uniquely keyed words currently queued for expansion in priority order.                                                  |
| **Incumbent**   | The cheapest complete regular path or collide meeting discovered so far.                                                    |
| **Collision**   | A word discovered from both collide roots. Its solution cost is the sum of the two lane costs.                              |

The search package separates its public contracts, scoring, traversal, and
exact evaluation:

- `contracts.py` defines `EdgeConstraints`, response models, and the
  `SearchAlgorithm` protocol.
- `scoring.py` defines **Search Nodes**, scorer preparation, and heuristic
  implementations.
- `search.py` performs budgeted database traversal with **Frontiers**.
- `igraph_search.py` provides exact traversal over exported parquet graph data.

`SearchAlgorithm` exposes regular and collide operations. The database-backed
implementation reads constrained dictionary links, while `IgraphSearch`
provides the same result shapes from an exported in-memory graph.

### Cost and path state

`MIN_EDGE_COST` is `1.0`. Link readers must supply finite `SearchEdge` costs at
or above that value; the database adapter constructs only unit-cost edges.
`SearchNode.cost` accumulates edge costs, `SearchNode.depth` counts links, and
parent references reconstruct the returned path. Cost and depth are therefore
independent even though current database traversal is unit-cost.

`GeneralizedShortestPathSearch.max_cost` defaults to `8`. Regular search applies it to
the path from start to target; collide search applies it independently to each
lane. It is an exclusive solution-cost limit, so every returned lane costs less
than `max_cost`.

Each expanded source word consumes one unit from `max_expansions`, independent
of the number of database queries. All source words popped in one iteration are
read by one batched query. Both collide lanes share the word budget. If the
budget ends during a batch, the query includes the prefix that still fits and
its children are admitted before the search returns.

### Frontier invariant

A **Frontier** retains the cheapest discovered **Search Node** for each word.
Only a strict cost improvement replaces that node, and every replacement is
eligible to re-enter the frontier so its cheaper path can propagate to
descendants. Its indexed **Open Set** contains each queued word at most once;
improving a queued word updates its priority rather than retaining an obsolete
path version.

Finite beam trimming retains the best eligible entries in the **Open Set** and
leaves discovered best paths intact. A trimmed word can therefore re-enter the
queue when a strictly cheaper path is found later.

## Search Workflows

### Regular search

1. The start node seeds one **Frontier**, and the scorer is prepared for the
   fixed target.
2. The lowest-priority live nodes are expanded within the cost and expansion
   limits.
3. Discovering the target records or improves the **Incumbent** without
   expanding the target.
4. Later nodes remain eligible while their path cost can improve the
   **Incumbent**. An admissible priority bound may additionally discard work
   that cannot improve it.
5. Search returns the cheapest target node discovered before the eligible queue
   or expansion budget is exhausted.

### Collide search

Collide search finds two outgoing paths from the supplied words to a common
descendant. This is a shortest-common-descendant problem, not a conventional
forward/backward search along one start-to-goal path.

1. Each root seeds its own **Frontier** and discovered-node map.
2. The lane with the lowest live priority expands next; equal priorities
   alternate between lanes.
3. Every admitted improvement is checked against the opposite lane's
   discovered nodes. A shared word creates or improves the **Incumbent**
   **Collision**.
4. Search continues after a collision while queued paths can still produce a
   cheaper meeting.

Each lane is scored against the fixed root of the other lane. These scores order
expansion but do not lower-bound common-descendant solutions, even when the
scorer is admissible for regular search. Collide pruning therefore uses path
cost: an expanded node must be able to traverse an edge costing at least
`MIN_EDGE_COST` while staying below both `max_cost` and the combined
**Incumbent** cost.

### Scoring and bounds

`bind_target(...)` prepares a scorer for one fixed target and reuses
target-specific state across batches. Regular search binds the requested target;
each collide lane binds the root of the other lane. Each admitted continuation
batch is scored together, allowing the embedding query and learned model to
process multiple candidates at once.

Learned and embedding heuristics are non-admissible by default because their
estimates can overstate remaining cost. A-star priorities are regular-search
lower bounds only when the heuristic is explicitly admissible and its weight is
between `0` and `1`, inclusive. Collide search never interprets scorer priority
as a solution bound. Every valid regular-search lower bound must be strictly
lower than the tighter of `max_cost` and the current **Incumbent** cost.

`best_first_search(...)` and `beam_search(...)` are the supported search
presets.

## Search Benchmark

The staged benchmark uses named profiles containing complete `EdgeConstraints`.
Its matrix crosses lemma/raw links, glosses/all lexical fields, and all/collide
Wink POS sets for regular and collide search. Each profile uses the 10 curated
cases plus 10 seed-42 dynamic cases with `max_expansions=300`. Screening is
complete for both modes; the selected finalists have also completed the four
100-case suites with `max_expansions=1000`.

Run screening from the repository parent:

```bash
uv run --directory apps --project search_agent python -m search_agent.main screening
```

Configurations with exceptions are ineligible. The remaining configurations
are ranked per mode by reachable success rate, mean optimality, and p95 latency.
The top three can then run through the four 100-case final suites:

```bash
uv run --directory apps --project search_agent python -m search_agent.main final \
  --regular-finalist ALGORITHM \
  --regular-finalist ALGORITHM \
  --regular-finalist ALGORITHM \
  --collide-finalist ALGORITHM \
  --collide-finalist ALGORITHM \
  --collide-finalist ALGORITHM
```

Omitting the finalist options uses the current ranked defaults. Typer also
exposes the available commands and option syntax through `--help`.

Raw and aggregate CSV files are ignored by Git. Every row records the profile,
algorithm, configured maximum cost, endpoint paths and lane link counts, exact
igraph cost, optimality, duration, status, and any exception.

See `search/findings.md` for the completed evaluation scope, measured results,
and current finalist status.

## Graph Contract

The web dictionary `all_links` JSONB field is
`w|l -> lexical key -> POS -> words`. Selecting the root `w` or `l` branch
applies the lemmatization rule once before lexical-field and POS filtering.
`graph.py` exports the same dimensions, including `target_pos`, into
`wiktionary_edges.parquet`. The POS dimension is the 18-value uppercase Wink
vocabulary carried by rich tokens; lowercase Wiktionary entry POS remains a
separate display/source-data field.

Dictionary vertices are lowercase. Database traversal and graph export both
lowercase link targets before resolving them to vertices, so capitalization in
display-oriented raw tokens cannot create a separate terminal or collision.

After reseeding processed dictionary data or changing
`flatten_lexical_blob_mapped`, regenerate `apps/search_agent/search/graph/*.parquet`
before using `IgraphSearch`:

```bash
uv run --directory apps --project search_agent python -m search_agent.search.graph
```

`IgraphSearch` validates required parquet columns and rejects unknown
`target_pos` values before constructing a graph.

## Cost Approximation

`DenseCostNetwork` predicts reachability and remaining graph cost under the
same settings used by search. Each 1,570-column row contains current and target
embeddings, pair interactions, the lemmatization flag, the lexical-field mask,
and the 18-value Wink POS mask. Dataset generation and
the word predictor used by `LearnedCostHeuristic` use the same numerical layout.

### Generate, train, and evaluate

Install the development dependencies with `uv sync --project apps/search_agent`.
Lightning, TorchMetrics, Captum, and notebook tools belong to the development
dependency group. The inference model imports none of them. Learned search uses a separately supplied model artifact. Configurable neural
bundles record their family and feature schema. Graph models additionally require
a JSON serving manifest identifying their lookup tables. `SEARCH_MODEL_PATH`
selects that artifact without changing search scoring. See the
[learning code guide](search/deep_learn/README.md) for package navigation and serving, and
[the experiment guide](search/deep_learn/EXPERIMENTS.md) for architectures, graph
features, screening plans, and result interpretation.

Run these commands from the repository root. Generation reads PostgreSQL
embeddings and the local graph snapshot. It writes one tensor dataset and a JSON
file containing its generation settings. Record the graph and embedding release
identifiers when known; `unrecorded` explicitly means provenance is unavailable.

```bash
# Generate exact distance/reachability labels without imposing an artificial class ratio.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.training.runner \
  --mode generate --data.graph-revision v1 --data.embeddings-revision unrecorded

# Train a reproducible baseline and write a separate candidate artifact.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.training.runner \
  --mode train --data.graph-revision v1 --data.embeddings-revision unrecorded

# Inspect all validated configuration options before starting an experiment.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.training.runner --help
```

Defaults use `search_agent/search/deep_learn/artifacts/datasets/cost_approx_dataset.pt` and
`search_agent/search/deep_learn/runs/baseline`, relative to the `apps` working
directory selected by these commands. Pass `--data.path` and `--output-dir` to
select other paths. Generation refuses to overwrite an existing dataset, and a
fresh training run requires a fresh output directory. Set
`--generation.reachable-share 0.6` only when intentionally changing the class
prior. This changes how reachability probabilities should be interpreted.

Pydantic Settings validates CLI values and environment variables prefixed with
`WORDRACE_TRAIN_`. Nested environment names use two underscores, such as
`WORDRACE_TRAIN_TRAINING__EPOCHS`; nested CLI names use dots, such as
`--training.epochs`. CLI values take precedence. `deep_learn/notebooks/train.ipynb` provides
the same workflow through typed Python settings rather than a second training
implementation.

### Evaluation partitions and metrics

`--data.split-by target` is the default. It keeps identical target embeddings
in one partition, including embedding collisions, because existing tensor files
do not retain word identifiers. Sources may still appear across partitions.
`source` holds out source embeddings instead of targets.
`configuration` holds out complete lemma/lexical-field/POS combinations; `row`
evaluates new pairs among potentially familiar endpoints and settings. The
80/10/10 fractions apply to groups, so row fractions can differ. Set
`--data.split-seed` independently of `--training.seed` to compare initialization
seeds on identical partitions. At least
one group is reserved for each partition, and validation must contain reachable
rows. These splits answer different questions and should use separate runs.

TorchMetrics accumulates statistics over the entire validation/test partition.
Distance MAE, residual population standard deviation, and R² include reachable
rows only. `cost_group_mae` averages each observed distance bin's MAE with
equal weight; bins are 0–15 and 16-or-more. This reveals errors hidden by common
short distances. Precision, recall, and specificity include both classes at a zero
logit cutoff. Regression is undefined when there are no reachable rows; R² is
also undefined with fewer than two. Undefined values are `null` in JSON reports.
The best checkpoint minimizes validation MAE. Test results are a final assessment
and must not drive iterative feature selection.

### Training artifacts and resuming

Each run stores the validated configuration, dataset SHA-256, supplied provenance,
feature count, split indices, CSV metrics, and complete Lightning checkpoints.
`checkpoints/last.ckpt` includes optimizer, scheduler, loop, callback, and loader
shuffle state for epoch-boundary resumption. Pass `--checkpoint` with the same
dataset content, split, training batch size, and optimization recipe; mismatches
are rejected. Evaluation can use another device or batch size, and dataset files
can be relocated when their contents remain identical.
Changing the epoch horizon changes the cosine schedule and requires a new run.
A file hash verifies dataset identity but cannot recover an unknown encoder's
model revision, pooling, precision, or generation method.

After training, `validation_metrics.json` evaluates the best validation
checkpoint. `candidate_model.pt` contains its architecture settings and CPU
tensors; load it through `deep_learn.models.bundles.load_model` without Lightning.
Keep `identity.json` with the bundle, including the structural schema when used.
`SavedWordPredictor.load` reads these bundles. Pass the resulting object to
`LearnedCostHeuristic`. Graph models require the
lookup files described by `serving.config.ServingManifest`. The original serving
checkpoint remains the default until another artifact is selected.

Test evaluation is explicit: use `--mode evaluate --checkpoint PATH` with the
matching model, objective, and data settings. For a single final run,
`--test-after-fit` also writes `test_metrics.json`. Screening queues reject this
flag so repeated experiments cannot silently evaluate the test partition.

`deep_learn/notebooks/feature_ablation.ipynb` uses the validation partition and the shared
feature-group boundaries. It reports mean absolute sensitivity and population
standard deviation, with each row counted once. Zero ablation can produce
unrealistic inputs; feature removal should be assessed through retraining and
route-search evaluation as well.

## Network Analysis

Open `search/network_analysis.ipynb` using the development Python kernel. It
reads local Parquets without querying PostgreSQL and compares normal/collide,
gloss/all-field, and raw/lemma profiles. The notebook covers directed degree
distributions, isolates and sinks, weak/strong components, reciprocity, degree
assortativity, sampled normal/collide distances, and high-degree words. Optional
bounded-neighborhood experiments cover clustering, Leiden communities,
count-matched and degree-preserving null models, and Laplacian spectra.

Run the notebook from any project directory. The search implementation is named
`igraph_search.py` so it cannot shadow the installed `igraph` package when the
kernel starts in `search/`. Restart an existing kernel after updating from a
version containing the conflicting module name. The first cell prints the
interpreter and library paths to make environment problems visible immediately.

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

## DB Interface Synchronization

Run `./db_gen.sh` from this directory to regenerate SQLAlchemy models from the
live schemas after Drizzle changes. This keeps the Python database interface in
sync with the TypeScript schema.

## PGVector

Dont forget to install pgvector on the database host, otherwise the code cant add the extension and create the vector column
