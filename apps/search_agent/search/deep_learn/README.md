# Learning to guide WordRace search

The model estimates how many legal moves remain from a word to a target and how
likely a route is to exist. Search uses those predictions to decide which word to
explore next. The practical measure is how many routes search finds within its
budget. Distance prediction error alone does not establish search quality.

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
`features.lookup.GraphFeatureLookup` supplies these inputs during both data
preparation and serving.

Language vectors are optional numerical representations of word meaning, read
from the archived embedding table during training and PostgreSQL during serving.
Missing vectors become zero vectors. `features.encoding.PairInputEncoder` computes
vector differences, products and similarities with the same layout as training.

## Code map

| Directory | Responsibility |
| --- | --- |
| `data/route_examples.py` | Freeze rule cases, sample word pairs, compute exact route labels and assemble datasets. |
| `data/loaders.py` | Validate datasets and keep complete word groups in separate training/evaluation partitions. |
| `features/graph.py` | Build and read background graph measurements. |
| `features/lookup.py` | Gather background inputs and count neighbours allowed by arbitrary rules. |
| `features/language.py`, `encoding.py`, `schema.py` | Define numerical columns, construct inputs and check their meaning. |
| `models/` | Define neural architectures, typed settings, tree artifacts and weight loading. |
| `training/` | Fit neural or tree models, calculate losses and save checkpoints. |
| `evaluation/` | Assess predictions, actual search and feature contributions. |
| `experiments/round.py` | Run controlled comparisons and freeze selection before final assessment. |
| `serving/predictor.py`, `config.py` | Load one model and its assets, then accept words and rules through one predictor interface. |
| `notebooks/` | Explore training and the contribution of feature groups interactively. |
| `runs/`, `artifacts/` | Store results, frozen source, datasets and weights outside source control. |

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

`FeatureInputs` selects language groups and the number of appended graph columns.
Saved column names verify meaning as well as size. `ExperimentSettings` combines
model, data, objective and training settings. Their owning classes document each
field. `models.legacy` reads metadata from existing version-1 experiment bundles.
Those completed runs and the plain production dense weights remain readable.

## Serving and release

`SavedWordPredictor.load(path, device)` accepts a neural weight file without graph
inputs or a serving manifest containing one model and its graph assets. A manifest
records file hashes, the word-to-vertex mapping and graph-feature settings. The
predictor accepts any valid `EdgeConstraints` through `bind_target`, which returns
a callable for batches of source words. `LearnedCostHeuristic` receives this
prepared predictor and converts its outputs into search priorities.

Graph models use the same background scope and local filtering during training
and serving. Configuration-specific graph tables are outside this serving format.
A model can accept every valid rule combination while still predicting poorly on
some combinations. Held-out-rule and actual regular/Collide evaluations measure
that distinction.

[EXPERIMENTS.md](EXPERIMENTS.md) describes the round, outputs and interpretation.
[LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) discusses research directions. Production
release requires live-graph alignment and ARM latency/memory checks on the shared
6 GB host.
