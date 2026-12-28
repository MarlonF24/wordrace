# Model experiments

The model suite trains cost and reachability predictors from an identified dictionary
graph. Every candidate accepts arbitrary dictionary-field and POS masks, both displayed
and base-form links, and all three traversal directions. The input meanings are defined
in [README.md](README.md#concepts-and-inputs).

## Run the suite

Provide `resources/graph/nodes.parquet`, `edges.parquet`, and `graph.json` beneath the
input directory, plus vertex-aligned language vectors at
`resources/vertex_embeddings.npy`. The graph identity must match the Parquet contents.
Preparation builds unrestricted raw/base-form background indices beneath `inputs/data`
and records graph provenance before those indices are reused.

From `apps/`, with the search-agent Python environment active:

```bash
# Keep the source checkout and package environment fixed throughout the run.
python -m search_agent.search.generalised_search.scoring.heuristic.learned.experiments.training_suite \
  --root /path/to/experiment --inputs /path/to/inputs \
  --source-revision FULL_GIT_COMMIT --workers 8
```

The command freezes its settings and writes the current phase to `status.json`.
Completed shards and dataset stages can be reused after interruption with identical
inputs and settings. Existing models or datasets from a different input schema are
not accepted as substitutes. Keep the installed package versions, verified CUDA
environment, and process exit status beside the logs.

Individual frozen fit recipes can be executed with:

```bash
python -m search_agent.search.generalised_search.scoring.heuristic.learned.training.fit \
  --recipe /path/to/recipe.json
```

## Data and model selection

1. Preparation verifies the graph and builds shared directed background indices.
   Their scope remains the unrestricted dictionary graph for every query rule set.
2. A small graph-only teacher learns exact labels for 128 targets, 32 mixed training
   rule families, and eight held-out families per evaluation stage. Its residual
   network has width 128 and one correction block, with up to 64 training epochs.
3. The teacher guides collection of search-frontier examples for a separate pool of
   512 targets. This dataset includes 256 mixed training families, 16 held-out families
   per evaluation stage, and traces for 16 targets per rule. The teacher's targets
   are excluded. Reverse breadth-first searches supply exact path costs and
   reachability labels, including words without language vectors.
4. Seven matched recipes compare a boosting control, two target-neighborhood tree
   sizes, a graph-only tree, and three graph-only neural models with and without
   target evidence and ranking supervision. All share labels and target partitions.
5. Validation prediction and actual regular/Collide search results select candidates
   before final assessment. A separate set of 96 targets and previously unsampled
   rule combinations measures the selected candidates. Serial CPU searches supplement
   parallel throughput measurements.
6. Selected candidates are packaged with checksummed graph assets and explicit search
   policies. These bundles are evaluation artifacts. The suite does not change the
   configured production model or publish weights.

A rule family is a dictionary-field/POS mask pair. Both word forms and all directions
of a family stay in the same data stage, so inverse-equivalent queries cannot leak a
held-out family into training. Whole target groups also remain in separate fit
partitions. Named game profiles are evaluation cases rather than a runtime whitelist.

## Outputs and interpretation

`bootstrap/` contains teacher data, its frozen recipe, and fit artifacts. `production/`
contains the larger exact-label dataset. `comparison/` contains the seven candidate
recipes and fits, validation evidence, the selection decision, fresh final-query
results, compact-search comparisons, and serving bundles. Each fit retains settings,
metrics, and checkpoints according to `training.fit`.

Per-case shards and assembled global stages retain all labels and partition metadata.
Redundant worker aggregate files are removed after complete global assembly to avoid
storing the same rows twice. The final completion marker is written after assessment
and packaging succeed; entering a phase alone does not establish that it finished.

Cost-prediction accuracy alone does not establish search quality. Compare reachable
success rate, path cost, expansions, time to first solution, total latency, and model
load/memory costs. Production selection also requires held-out rule combinations and
actual regular and Collide searches on the production platform. Use one explicitly
configured model and preserve each feature's graph scope when serving it.

## Compare search policies

A `EvaluationCandidate` describes a model and its evaluation settings. Create several candidates
from the same fitted model with distinct `name` values and different `search` policies.
The existing `experiments.model_comparison.assess` runs them on identical frozen queries and
uses the shared `search.benchmark.measure_query` for each operation. Its `modes` argument
can restrict assessment to regular or Collide search.

```python
# Compare the same fitted model with ordinary and deliberately asserted bounds.
ordinary = candidate.model_copy(
    update={
        "name": "model-w1",
        "search": SearchPolicies(regular=SearchPolicy(heuristic_weight=1)),
    }
)
asserted = ordinary.model_copy(
    update={
        "name": "model-w1-asserted",
        "is_admissible": True,
    }
)
```

The candidate's `is_admissible` and `is_consistent` values configure the final heuristic,
using the contracts defined by `BoundHeuristic`. They are caller assertions; training
and finite evaluation samples do not prove them. Penalties and missing-value handling
are part of the final heuristic and must satisfy the asserted contract too. Assertions
are false by default. A-star weights above one do not preserve an admissibility claim.
The search currently reopens improved paths regardless of the consistency declaration.

Choose weights on validation evidence before assessing held-out outcomes. Retain the
ordinary and asserted variants at the same weights, and compare failures, exact path
costs, expansions, scored words, and feature/inference timings. A false bound can make
search return a longer route or miss a route entirely. Faster termination alone does
not establish that the assertion is useful.
