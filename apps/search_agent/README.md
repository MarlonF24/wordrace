# WordRace Search Agent

Search services for the WordRace dictionary graph. The API defaults to `SEARCH_ALGORITHM=uniform_cost`, which traverses saved graph arrays without database queries.

## Running the API

The server reads `API_HOST` and `API_PORT`; local defaults are `127.0.0.1:8000`.

```bash
uv run --directory apps --project search_agent python -m search_agent.main serve
```

`GET /health` is reserved for process/container readiness checks.

Run worker commands as modules with `python -m search_agent...` so Python resolves
their package imports. Imports within the same component use relative paths of up
to three levels. Imports across components, such as a learned scorer importing
graph contracts, use the full package path to make the dependency clear.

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

from search_agent.search.contracts import MeetingResult
from search_agent.search.generalised_search.algorithm import (
    GeneralisedShortestPathSearch,
)
from search_agent.search.generalised_search.link_lookup.array_lookup import ArrayGraph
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
algorithm can add the two pending path-cost bounds and the minimum edge cost
when both readers permit exactly reversed steps. This is safe because every
shared discovered word is checked for a meeting immediately. Collide uses the
weaker minimum of the two path-cost bounds, since its paths may meet words
already explored by the other lane.

The scorer declares two separate guarantees. `is_upper_bounded_by_current_cost`
means its priority is at most the cost already spent on that path.
`is_lower_bound_on_total_cost` means its priority is at most the cost of completing
that path to the opposite root, using its own reader's rules. The latter can prune
meeting solutions when its reader permits every reversed step of the other reader.
It also applies when the other root is stationary. For example, outgoing/incoming
readers qualify on both sides; a bidirectional reader paired with an outgoing reader
qualifies on the bidirectional side. Two outgoing Collide readers generally do not
qualify: reaching a common descendant can be cheaper than reaching the opposite root.
The algorithm derives these relationships from the bound readers' constraints.

Queue-wide stopping also requires retaining every route prefix. A finite queue limit
or a per-lane cost cap below the complete-route cap disables that stopping shortcut.
Each eligible frontier supplies a separate bound on the whole solution; the algorithm
uses the strongest applicable bound without adding complete-route estimates together.

`FrontierSelection.LEAST_WORK` uses `start_work` and `target_work` to compare the work
of reading the two queues. The defaults count queued words. Array readers can instead
count the stored links those words would require reading. Both callbacks must use the
same units. These estimates affect which side expands, independently of route costs
and the scorer's ordering within each side.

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

The script resolves the Hub revision to an exact commit, generates all nonempty
dictionary vocabulary keys, including multiword terms, without definitions, uses PostgreSQL COPY, and rebuilds the vector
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
It contains `nodes.parquet`, `graph.json`, `tagged/layout.json`, and six NumPy arrays for incoming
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

## Search state and scoring

A `SearchNode` records a word, accumulated cost, depth, and parent. `best_by_word`
retains the cheapest admitted path for each word, including expanded and beam-trimmed
paths. OPEN holds at most one stored priority per word. Admitting a cheaper path
immediately removes its obsolete OPEN entry before deciding whether to enqueue it.

Lookup factories have a fixed direction and bind request rules through
`bind_constraints`. Bound lookups expose their `LinkLookupConstraints`. Scorer
factories bind both live `FrontierView` objects. These read-only interfaces expose
current properties; retaining a view remains valid when beam trimming replaces OPEN.
Priorities stay fixed once enqueued, until a cheaper path is admitted and rescored.

Uninformed and informed scorer bases describe their use of domain information.
`PathMetricsScorer` supplies cost/depth-only formulas. `HeuristicScorer` prepares
`h(candidate_word, opposite_root_word)` under the owning lookup's constraints.
Uniform cost uses `g`; greedy uses `h`; A-star uses `g + weight * h`. Zero weight
avoids heuristic work. Concrete embedding and learned heuristics live in their own
implementation modules; the heuristic contract has no numerical or DB dependency.

Assembly opens a DB session for each complete database-backed search and converts
meeting paths into the requested game result. Expansion pops a
batch, reads links, constructs children, and admits strict improvements. It returns
the number of words expanded separately from admitted children. The algorithm
checks meetings and publishes an improved result before awaiting scoring again.
It then enqueues useful continuations and trims the optional beam.

`max_cost` exclusively bounds combined solution cost in every constructor.
`max_lane_cost` exclusively bounds either individual path. Given an incumbent,
the algorithm computes the minimum of its cost and `max_cost`, then limits admitted
nodes by that value and `max_lane_cost`. Continuations must additionally leave room
for `MIN_EDGE_COST`. Boundary children can complete meetings without expansion.

Bound scorers expose `f <= g` and fixed-target `f <= g + h*` guarantees. Both default
to false. The second alone cannot bound a Collide meeting. Remaining cost at the
goal is zero. Queue/cost limits and the graph-direction assumptions determine
whether global stopping proofs apply. A finite beam retains the best eligible
stored priorities and preserves discovered paths, but sacrifices completeness and
optimality; trimmed words reenter only after a strict cost improvement.

## Search Benchmark

The shared runner accepts frozen `BenchmarkCase` records and named async operations.
Model-free and learned evaluations share timing, failure recording, result validation,
and reference handling. Candidate selection and prediction-quality reports remain
in the learned package. Unmeasured telemetry is null rather than an invented zero.

```bash
# Compare explicitly selected backends using frozen endpoint/rule cases.
uv run --directory apps --project search_agent python -m search_agent.main benchmark \
  --cases cases.json --output results --algorithm array --algorithm igraph
```

Each JSON case contains `identifier`, `start`, `target`, `mode` (`regular` or
`collide`), and complete `constraints`. Optional `reference` metadata distinguishes
reachable costs, unreachable pairs, and unavailable answers. Output files are
`queries.parquet` and `summary.csv`. Failed queries stay in timing summaries; pooled
percentiles and averages of per-rule percentiles have distinct names.

Arrays and the exact oracle share a snapshot. Live DB traversal has broader token
coverage, so snapshot costs are diagnostic for DB runs and optimality metrics remain
unset. The runner uses each search's cooperative timeout; it adds no outer timeout
that could discard an incumbent. Igraph is an unbounded exact backend.

## Graph Contract

`dictionary.all_links` is authoritative for relations, grouped as
`word|lemma -> dictionary field -> contextual token POS -> token strings`. The live DB
lookup lowercases targets and deduplicates them without adding vocabulary queries.

`search.graph.export` exports its projection onto every nonempty `Words` key without
whitespace, including isolated vertices. Nodes and edges come from one read-only,
repeatable-read snapshot. Embedding coverage never selects graph vertices.

Raw exports contain `nodes.parquet`, `edges.parquet`, and `graph.json`. Nodes contain
`node_id` and `word`; edges contain `source_id`, `target_id`, `edge_type`, `lemmatized`,
and `target_pos`. `GraphIdentity` records hashes, counts, and label ordering.
Compact assets copy the exact node bytes and identity and add tagged incoming/outgoing
arrays. Equal dimensions cannot substitute for matching identities.

```bash
# Export a new immutable graph directory; completed exports are never overwritten.
uv run --directory apps --project search_agent python -m search_agent.search.graph.export --help
```

Arrays support outgoing, incoming, and their union. Existing raw/lemma background
measurements retain their original directed meaning. Game destination-field-presence
validation is a separate known difference and is not applied by this search graph.

## Cost Approximation

`DenseCostNetwork` predicts reachability and remaining graph cost under the
same settings used by search. Each 1,570-column row contains current and target
embeddings, pair interactions, the lemmatization flag, the lexical-field mask,
and the 18-value Wink POS mask. Dataset generation and
the word predictor used by `LearnedCostHeuristic` use the same numerical layout.

### Generate, train, and evaluate

`data.route_examples` is the production generator. It samples graph vocabulary,
freezes held-out field/POS families, and expands both word forms and all traversal
directions. Missing language vectors follow the feature provider's zero-vector rule.
The training runner accepts existing datasets and supports train, validate, and
evaluate; generation has its own entrypoint.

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
tensors; load it through `generalised_search.scoring.heuristic.learned.models.bundles.load_model` without Lightning.
Keep `identity.json` with the bundle, including the structural schema when used.
`SavedWordPredictor.load` reads these bundles. Pass the resulting object to
`LearnedCostHeuristic`. Graph models require the
lookup files described by `serving.config.ServingManifest`. The original serving
checkpoint remains the default until another artifact is selected.

Test evaluation is explicit: use `--mode evaluate --checkpoint PATH` with the
matching model, objective, and data settings. For a single final run,
`--test-after-fit` also writes `test_metrics.json`. Screening queues reject this
flag so repeated experiments cannot silently evaluate the test partition.

`generalised_search/scoring/heuristic/learned/notebooks/feature_ablation.ipynb` uses the validation partition and the shared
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
