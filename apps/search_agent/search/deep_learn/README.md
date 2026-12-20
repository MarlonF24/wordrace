# Learning to guide WordRace search

The learned heuristic estimates how many legal moves remain from a word to a target.
It also estimates whether that target is reachable. Search uses these predictions
to choose which discovered words to explore next. Lower prediction error can help,
but the main practical measure is how many routes search finds within its budget.

## Required coverage of game rules

Production models must accept every valid combination of dictionary fields,
parts of speech and displayed-word/base-form settings. One configured model
serves requests. Named profiles are useful evaluation cases, rather than a list
of configurations supported by the product.

Training and validation must vary the rule masks. Evaluation must include entire
rule combinations absent from training and actual searches for both game modes.
Graph features must be available for arbitrary masks without preparing a separate
whole-graph index for each combination.

The representative-profile experiments below use graph-specific measurements.
Their results demonstrate performance within those graphs and do not establish
coverage of arbitrary rules. Those artifacts are not ready for general deployment.

## Where to start

| Directory | Responsibility | Main entry points |
| --- | --- | --- |
| `data/` | Choose word pairs, compute exact labels and load training partitions. | `route_examples.py`, `loaders.py` |
| `features/` | Define numerical inputs and prepare language or graph measurements. | `language.py`, `graph.py`, `encoding.py`, `schema.py` |
| `models/` | Define prediction networks, their settings and saved weight formats. | `config.py`, `bundles.py`, `dense.py`, `residual.py`, `endpoint.py` |
| `training/` | Train models, calculate losses and save checkpoints. | `config.py`, `runner.py`, `task.py`, `objectives.py` |
| `evaluation/` | Measure predictions and actual route search, then render reports. | `predictions.py`, `assessment.py`, `routes.py`, `reporting.py` |
| `experiments/` | Describe comparisons and execute their ordered trials. | `plans.py`, `round_plan.py`, `queue.py`, `round.py` |
| `serving/` | Accept words and rules, load the required inputs and predict. | `predictor.py`, `config.py`, `prepare.py` |
| `notebooks/` | Run interactive training and feature-removal analysis. | `train.ipynb`, `feature_ablation.ipynb` |
| `artifacts/` | Store downloaded weights and generated tensor datasets. | Binary files, excluded from source control. |
| `runs/` | Store experiment configurations, frozen source, weights and reports. | Each run is a reproducible record, excluded from source control. |

[EXPERIMENTS.md](EXPERIMENTS.md) explains the model families, evaluation populations
and complete experiment commands. [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)
explains the external research relevant to further experiments.

## From examples to predictions

1. `data.route_examples` samples source/target pairs under named game rules. A reverse
   breadth-first search supplies exact remaining distances to each target.
2. `features.graph.GraphFeatureIndex` stores each word's degrees, strongly connected
   component and distances to/from fixed reference words. Its `pairs` method gathers
   measurements for an ordered source/target pair without traversing the graph again.
3. `data.loaders.CostDataModule` checks the saved feature names and dataset hashes,
   then keeps complete target groups together when splitting training and evaluation.
4. `models.bundles.build_model` constructs the family selected by its settings.
   Every neural family returns `models.outputs.CostPrediction`.
5. `training.task.CostTask` connects the network to Lightning and the losses.
   Architecture code stays independent of training, metrics and experiment queues.
6. `evaluation.routes` tests whether those predictions actually improve search.
   The same route budget and legal links apply to every compared model.

## Model families and their configuration

An MLP is a neural network made from fully connected layers. These families differ
in how they process the inputs. The language-only control and graph-only models
are both neural models. An experiment name such as `baseline` names a comparison's
control run, rather than a separate kind of architecture.

| `architecture` | Settings type | Processing |
| --- | --- | --- |
| `dense_mlp` | `DenseMLPSettings` | Process selected inputs through progressively narrower layers. |
| `residual_mlp` | `ResidualMLPSettings` | Project the inputs, then add learned corrections to the hidden values. |
| `endpoint_mlp` | `EndpointMLPSettings` | Project source, target and shared context separately, then join them. |
| `endpoint_attention` | `EndpointAttentionSettings` | Let those three representations exchange information before joining them. |

`models.config.ModelSettings` is a Pydantic discriminated union: the `architecture`
value selects the settings type. Options belonging to another family are rejected.
For example, `heads` cannot silently configure a residual MLP. Endpoint models
currently require language vectors, and attention head count must divide token width.

A graph-only residual recipe can use this model configuration:

```json
{
  "architecture": "residual_mlp",
  "features": {
    "language": "none",
    "graph_feature_count": 270
  },
  "width": 128,
  "blocks": 1,
  "dropout": 0.1
}
```

Pass this object as the training CLI's `--model` JSON argument, or construct
`ResidualMLPSettings` and pass it to `ExperimentSettings.model` in Python.

Here 270 is the complete graph layout for 32 reference words. It must equal the
number of names in the dataset's graph sidecar. Width and block count are examples,
rather than a claim about a particular saved candidate's recipe.

`FeatureInputs` selects language groups and the number of appended graph columns.
`EndpointProjection` describes source/target projections. `AttentionLayers` contains
options relevant to attention. `ExperimentSettings` combines these model settings
with independent data, objective and training settings. Complete field meanings
are documented in their owning Pydantic classes.

## Feature meaning and serving

A complete numerical row has language/rule columns in the order defined by
`features.language.COST_FEATURE_WIDTHS`, followed by named graph measurements.
Python code selects base groups through `FeatureGroup` enum members, while saved
schemas retain their stable string values. Models select the groups they need
from that layout. This preserves existing
trained weights without giving the search loop knowledge of tensor positions.

`features.schema.InputSchema` records group names, widths and ordered graph-column
names. Matching the number of columns is insufficient: exchanging source and
target measurements would change their meaning while preserving tensor shape.
New exported bundles contain this schema. The original experiment bundles use
version-1 metadata and retain their run's `identity.json` as the schema record.
Pydantic selects the saved schema through its declared discriminator: the version
for artifacts and the architecture for settings. `models.legacy` contains the fixed
conversion needed to read the archived flat fields. New recipes construct settings
objects directly and new families do not extend that historical conversion.
The original plain dense weights remain readable for archived analyses. Runtime
search uses one configured predictor, with no automatic model substitution.

The runtime interface is `serving.predictor.WordPairPredictor`:

1. `bind_target(target, session, constraints)` prepares a target and rules once.
2. The returned asynchronous callable accepts batches of source words.
3. It returns each word's estimated distance and reachability probability.

`LearnedCostHeuristic` accepts a prepared predictor object. It clips negative
distance estimates, applies an optional reachability penalty and assigns priorities
to search nodes. The application loads the object before constructing the heuristic:

```python
from pathlib import Path

import torch

from search_agent.search.deep_learn.serving.predictor import SavedWordPredictor
from search_agent.search.scoring import LearnedCostHeuristic

# Load the saved model and its lookup configuration at the application boundary.
predictor = SavedWordPredictor.load(Path("bundle/serving.json"), torch.device("cpu"))
heuristic = LearnedCostHeuristic(predictor)
```

`SEARCH_MODEL_PATH` selects the weight file or JSON manifest loaded when the HTTP
service starts. Its default points to `artifacts/models/serving/serving.json`. Both regular and
Collide requests use the same selected model. The general-model release remains
on hold while its features and rule-generalization evaluation are corrected.
Missing or invalid model files stop startup. Rule-specific graph arrays are loaded
when a search first requests those rules.

`SavedWordPredictor` reads language vectors only for a model that uses them.
Graph-only prediction gathers saved measurements by word ID and performs no
embedding queries. `PairInputEncoder` computes vector differences, products and
similarities with Torch operations. `EncodedNeuralModel` joins that encoder with
a trained network, so numerical preparation can be included in a future tensor
export. Looking up words and saved graph rows remains outside that numerical model.

`serving.graph_lookup.GraphFeatureLookup` keeps the word-to-ID mapping and gathers
saved measurements for the exact game rules. Its profile mapping uses typed
`EdgeConstraints` keys. The predictor holds that prepared component when its model
requires graph inputs.

A graph model requires a `ServingManifest`, which identifies the model, node table,
ordered feature names and one index for each supported set of game rules. File
hashes fix the selected lookup tables, including reference-word IDs and their order.
An unsupported set of rules raises an error. It never silently uses measurements
from a different graph. One profile is retained for reuse. Concurrent bound searches
can temporarily hold other profiles until those searches finish.

## Prepare a graph model for serving

Run this on the training machine, where the original graph-feature files are
available. The output directory must be new. These paths illustrate a preparation
command and should be replaced with the selected run and its actual inputs.

```bash
# Verify training inputs and package the model with its saved lookup tables.
PYTHONPATH=apps python -m search_agent.search.deep_learn.serving.prepare \
  --run-dir /path/to/selected-run \
  --dataset-dir /path/to/profile-dataset \
  --nodes /path/to/wiktionary_nodes.parquet \
  --output-dir /path/to/serving-candidate
```

Preparation verifies the training manifests and compares gathered graph values
with recorded examples. It writes `serving.json` last. Copy the completed directory
together, then point `SEARCH_MODEL_PATH` at that JSON file. This prepares files and
configuration. Production image packaging, resource measurement and rollout remain
separate deployment steps. The Docker build downloads `serving/**` from the pinned model revision, including
the manifest, weights and lookup tables. A new release keeps that directory layout.

The named `collide-*` profiles describe allowed edges. Current learned-model route
benchmarks test directed source-to-target routes under those restrictions. They do
not establish performance for Collide's two outgoing paths meeting at a word.

## Add an experiment without growing one general-purpose model

For a new neural family, add its implementation under `models/`, add its Pydantic
settings to the discriminated union and add its constructor to `build_model`.
Include its type in `NeuralModel` and return `CostPrediction`. Reuse existing input
preparation when its measurements fit. Introduce a new feature schema/provider
when the new idea needs different information. Keep new losses in `training/`
and comparisons in `experiments/` rather than adding architecture flags to search.

An IQE model would belong to a separate family: it would encode each word and
compare those representations using an asymmetric distance function. It must
choose source-owned and target-owned inputs deliberately. Encoding the entire
ordered pair as each word's representation would lose the intended shared-word
structure. Reachability still needs its own treatment. IQE is not implemented here.

The useful first PHIL-inspired experiment belongs primarily to data generation:
record the candidates considered by our searches and label their remaining
distances with exact reverse BFS. That experiment can reuse existing model
families. The full PHIL architecture, including its graph neural network and
search memory, would be a separate larger implementation.
