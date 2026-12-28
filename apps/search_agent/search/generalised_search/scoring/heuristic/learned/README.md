# Learning to guide WordRace search

The model estimates the minimum remaining route cost from a word to a target
and how likely a route is to exist. Search uses those predictions to decide which word to
explore next. The practical measure is how many routes search finds within its
budget. Cost prediction error alone does not establish search quality.

The learning interfaces predict minimum route **cost**. Current generators give
every legal move cost 1 and use unweighted graph routines, so labels equal the
number of moves. Supporting weighted edges later requires changing label
generation and validating cost groups and graph features. Cost-based names do
not imply that weighted generation is already implemented.

## Reading experiment results

Each experiment directory under `runs/` contains its own results. For the completed
target-neighbourhood experiment, start with
[`runs/targeted-round/REPORT.md`](runs/targeted-round/REPORT.md). Generated run files
are kept outside source control. That report links the plots, numerical summaries,
per-query records and production ARM measurements.

Search reports distinguish finding a legal route from finding a shortest route:

| Field | Meaning |
| --- | --- |
| `success` | A legal route was returned within the configured search limits. |
| `exact` | Minimum possible move count from an independent graph calculation. A negative value represents an unreachable pair. |
| `length` | Number of moves in the returned route. Collide adds the moves in both outgoing paths. |
| `extra_moves` | `length - exact` for successful reachable queries. Zero means the route is shortest. |
| `seconds` | Time to complete the query, including any search after the first solution. |
| `first_solution_seconds` | Time until the first legal solution, when one was found. |
| `expansions` | Number of words whose outgoing links were read, shared across both lanes. |
| `scored_words` | Number of candidate words passed to the heuristic, including repeated scoring. |
| `feature_seconds`, `inference_seconds` | Time constructing model inputs and evaluating the model, respectively. These exclude database costs in offline evaluation. |

`evaluation.search_evaluation.write_route_report` first summarizes reachable queries within
each rule case, then averages those summaries with equal weight per case. In
`summary.csv`, `p95_ms` therefore means the **mean of the individual rule cases'
95th-percentile times**. It is not the 95th percentile of all requests pooled
together. Failed searches remain in timing statistics. `extra_moves` averages
successful routes, so read it alongside success rate.

Offline route timing excludes graph construction, asset loading, HTTP and database
access. It cannot establish production throughput. `evaluation.production_evaluation` measures
asset loading, live-database searches, saved-link searches and compact regular BFS
in separate resource-limited executions. Its JSON reports retain execution time,
time including admission waits, batch duration, query errors and peak memory.

## Concepts and inputs

A **vertex** represents a dictionary word. A directed **edge** represents a move
from one word to another through a dictionary entry. `EdgeConstraints` specifies
which dictionary fields, parts of speech and displayed-word/base-form links are
allowed. A **rule mask** is the selection of enabled fields or parts of speech.

A **background graph** includes every field and part of speech for one word-form
setting. There are two background graphs: displayed words and base forms, such as
`eats` and `eat`. Their vertex IDs refer to the same words.

A **reference word**, called a landmark in the settings, is a fixed vertex.
Distances to and from reference words describe where each endpoint lies in the
background graph. A **strongly connected component** is a group of vertices in
which every vertex can reach every other vertex by following directed edges.
These measurements always describe the background graph, even when a request
permits fewer edges.

**Local features** describe a particular word under the requested rules. They
count distinct legal incoming and outgoing neighbours. An incoming neighbour can
move to that word. An outgoing neighbour can be reached from it. Tagged adjacency
arrays retain each relation's word form, field and part of speech together, so
these counts can be filtered without constructing a graph for each request.
`features.graph.lookup.GraphFeatureLookup` supplies these inputs during both data
preparation and serving.

**Relation histograms** count neighbours separately for each field/POS label.
Filtering these counts by a request's rules gives cheap evidence about which kinds
of links remain. A neighbour with several labels can contribute more than once.

A **path witness** stores one real route to or from a reference word, together
with the fields and parts of speech used along it. A request can reuse that route
whenever it permits all those labels. Compatible source-to-reference and
reference-to-target routes give a legal route length. Missing compatible stored
routes mean that the table has no answer. See `features.graph.paths.PathWitnesses`.

Language vectors are optional numerical representations of word meaning, read
from the archived embedding table during training and PostgreSQL during serving.
Missing vectors become zero vectors. `features.assembly.PairFeatureAssembler` computes
vector differences and scalar similarities with the same layout as training.
It has no trained weights. Learned projections or transformer layers are part of
the numerical model, after these inputs have been assembled.

The embedding heuristic delegates cosine normalization to scikit-learn. Learned
feature rows retain their existing formula, `dot / (source_norm * target_norm +
1e-12)`, because changing that formula would change inputs to saved weights.
SciPy's pairwise distance matrices would compute unnecessary candidate-to-candidate
comparisons here. NumPy and Torch already provide the row-wise norms and products.

## Code map

| Directory | Responsibility |
| --- | --- |
| `data/route_examples.py` | Freeze rule cases, sample word pairs, compute exact route labels and assemble datasets. |
| `data/loaders.py` | Validate datasets and keep complete word groups in separate training/evaluation partitions. |
| `features/graph/index.py` | Build and read background graph measurements. |
| `features/rules.py` | Define model rule flags and the joint labels used by stored dictionary links. |
| `features/graph/lookup.py` | Gather background inputs and count neighbours allowed by arbitrary rules. |
| `features/graph/paths.py` | Build and filter bounded real paths through reference words. |
| `features/language/lookup.py` | Define the embedding-provider interface and retrieve aligned PostgreSQL vectors. |
| `features/language/vectors.py` | Calculate vector comparisons used by language features. |
| `features/pair_lookup.py` | Combine injected language and graph providers into aligned word-pair inputs. |
| `features/assembly.py`, `schema.py` | Assemble numerical rows and define their shared column meanings and label conventions. |
| `models/` | Define neural architectures, typed settings, classical-model artifacts and weight loading. |
| `training/` | Fit neural or classical models, calculate losses and save checkpoints. |
| `evaluation/` | Assess predictions, actual search and feature contributions. |
| `experiments/training_suite.py` | Prepare graph inputs, fit the teacher, and run the complete model comparison. |
| `experiments/data_preparation.py` | Generate resumable rule shards and assemble their training, validation, and test stages. |
| `experiments/model_comparison.py` | Fit the seven matched recipes and assess selected candidates on fresh rules and targets. |
| `experiments/candidate_execution.py` | Execute frozen recipes in separate processes and package selected serving artifacts. |
| `serving/predictor.py`, `config.py` | Load one model and its assets, then accept words and rules through one predictor interface. |
| `notebooks/` | Explore training and the contribution of feature groups interactively. |
| `runs/`, `artifacts/` | Store results, frozen source, datasets and weights outside source control. |

## Library responsibilities

Use library functionality for general processing and keep game-specific rules in this package.

| Library | Responsibility |
| --- | --- |
| Pydantic and pydantic-settings | Validate configuration, model metadata and benchmark rows. Serialize typed settings and undefined metrics to JSON. |
| Python csv | Preserve null cells separately from empty strings in benchmark files. JSON encodes path arrays within those cells. |
| Lightning | Run training, resume optimizer state, stop early and select checkpoints. |
| TorchMetrics | Accumulate regression and classification metrics over complete partitions. |
| NumPy and PyTorch | Group equal rows, calculate vector norms and reduce tensor statistics. |
| SciPy | Resample paired held-out groups and calculate percentile confidence intervals in validation diagnostics. |
| igraph | Calculate directed distances, connected components and other graph measurements. |
| Captum | Attribute model predictions to input features. |

Project code owns legal-link filtering, exact labels, the separation of complete target
or rule groups between partitions, and experiment selection. These rules describe
WordRace's learning task. For example, bootstrap resampling must keep every row of
one held-out group together and preserve the contribution of differently sized groups.
The SciPy call in `evaluation.prediction_evaluation.grouped_error_interval` applies that rule.

## Models and configuration

`models.config.ModelSettings` is a Pydantic discriminated union. Its `architecture`
field selects the settings type, and options belonging to another architecture
are rejected.

| Architecture | Processing |
| --- | --- |
| `dense_mlp` | Pass the selected numerical inputs through fully connected layers. |
| `residual_mlp` | Project the inputs, then add learned corrections to hidden values. |
| `endpoint_mlp` | Project source, target and shared context separately, then combine them. |
| `endpoint_attention` | Let those representations exchange information before combining them. |
| `iqe` | Encode both words with shared rule-conditioned weights, then apply the official asymmetric-distance component. |

`FeatureInputSettings` selects language groups and the number of appended graph columns.
GraphFeatureSettings.column_names() owns the graph column order. Input widths and endpoint selections follow those declarations. Saved column names verify meaning as well as size. `ExperimentSettings` combines
model, data, objective and training settings. Their owning classes document each
field. Language inclusion is a boolean. Elementwise product vectors are absent.
Current neural artifacts use format 5 and classical artifacts use format 4.
Read earlier artifacts with their frozen experiment source, which preserves their original column layout.

## Serving and release

`LearnedCostPredictor.load(path, device)` accepts one serving manifest containing
a neural or classical model and its required assets. Numerical model files are
loaded separately through `models.bundles.load_inference` for analysis. A manifest records file hashes, the word-to-vertex mapping,
graph-feature settings and search policies. The
predictor accepts any valid `LinkLookupConstraints` through `bind_target`, which returns
a callable for batches of source words. `PredictedCostHeuristic` receives this
prepared predictor and converts its outputs into queue scores.
`search.assembly.build_learned_search` constructs separate regular and Collide algorithms around that same model.
`models.bundles.load_inference` supplies the common numerical inference interface.

Both feature families follow the same organization: their implementations live
under `features/language/` or `features/graph/`, with provider interfaces and
implementations in each family's `lookup.py`. Shared column definitions, rule
encoding and feature assembly live directly under `features/`.

`LearnedCostPredictor(model, feature_lookup)` receives two prepared dependencies.
`CostModel` describes a numerical model that accepts complete input rows and exposes
its own feature requirements and execution device. Neural families inherit that
metadata behavior from `NeuralCostModel`. Classical estimators expose the same
properties directly. There is no separate runtime container around a fitted model.

`PairFeatureLookup` receives the embedding provider, graph provider, word-ID mapping,
tensor assembler and execution device explicitly. It prepares the fixed target once,
then returns aligned input rows for source words. The predictor owns batching and
the association of model outputs with words. Its `load()` method is the composition
point that reads a manifest and constructs these components. Tests or other callers
can supply providers directly through the same constructor.

Graph models use the same background scope and local filtering during training
and serving. Configuration-specific graph tables are outside this serving format.
A model can accept every valid rule combination while still predicting poorly on
some combinations. Held-out-rule and actual regular/Collide evaluations measure
that distinction.

[EXPERIMENTS.md](EXPERIMENTS.md) describes the round, outputs and interpretation.
[EXPERIMENT_HISTORY.md](EXPERIMENT_HISTORY.md) condenses earlier findings and archive locations.
[LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) evaluates research directions and the conditions needed for a fair comparison. Production
release requires live-graph alignment and ARM latency/memory checks on the shared
6 GB host.

### Search limits and validation

Public search methods and constructors use Pydantic call validation with positive
or nonnegative numeric types. Invalid values fail before database or model work.
Model settings use field constraints for individual values. Cross-field validators
remain responsible for relationships such as matching graph features to model inputs.

Each search creates one request-local expansion reader. Traversal yields each
cheaper solution before awaiting further work. A shared runner consumes
these solutions, applies one traversal timeout, and retains the latest solution
when its timeout or expansion budget ends. The traversal generators contain no
timeout contexts or limit-exception handling. The runner closes traversal on every
exit and returns its retained result after handling its own limits.

An unlimited timeout schedules no timer. The production resource check
passes its duration to the public search method rather than adding an outer timer.
A caller can still wrap the entire request in `asyncio.timeout`, including target
preparation. That caller owns the cancellation, which propagates normally. A lookup's
own `TimeoutError` also propagates. The search consumes its own timeout expiry and
returns the best route it discovered. Synchronous work can overrun until the reader
yields control to the event loop.

## Traversal direction and dataset isolation

The shared rule row ends with three direction columns in `EdgeDirection` order:
outgoing, incoming, and bidirectional union. Training and serving use the same
encoding. Raw/lemma background features retain the original directed graph meaning;
request-specific neighborhood evidence and shared witness routes follow traversal.

Each field/POS family stays within one rule stage across both forms and all three
directions. Target partitions use explicit IDs. Inverse-equivalent directed queries
and symmetric union queries are retained in test before validation before training;
lower-priority copies are excluded without moving target groups. Ranking partners
remain within the retained training rows.

The sole production generator is `data.route_examples`. Finite datasets and generic
diagnostics live in `data.storage`; the embedding-sampled generation option has
been removed. Dataset format 3 and serving format 3 require aligned graph identity
metadata. New direction-aware models require fresh training and held-out-rule plus
regular/Collide evaluations. Named profiles are evaluation cases, not serving limits.
