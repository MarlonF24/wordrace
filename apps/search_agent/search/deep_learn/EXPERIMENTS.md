# Distance-model experiments

The model estimates the remaining number of directed moves and whether a target
is reachable. Model development uses validation data. The serving model remains
separate from experimental candidates.

## Code responsibilities

| Module | Responsibility |
| --- | --- |
| `cost_model.py` | Deployed baseline architecture and the shared language-feature layout. |
| `models.py` | Experimental architectures, input selection, and portable inference bundles. |
| `objectives.py` | Regression/classification losses, training-derived distance weights, and distance-group MAE. |
| `training.py` | Validated settings, data partitions, Lightning training, checkpoints, and explicit evaluation. |
| `structural_features.py` | Map saved vectors to graph vertices and prepare row-aligned graph features. |
| `experiment_plans.py` | Build small screening plans from named hypotheses. |
| `experiments.py` | Execute a plan sequentially and summarize validation results. |
| `evaluation.py` | Compare selected runs on saved validation rows and explain error patterns. |
| `feature_ablation.py` | Measure prediction sensitivity to zeroing feature groups. |

The queue uses a fresh process for each trial. Its manifest records every setting,
including defaults. Each trial writes its configuration, split indices, data
fingerprints, training curves, best/last checkpoints, validation metrics, and
`candidate_model.pt`. The suite writes `status.json`, logs, and a validation
leaderboard. A resumed queue skips completed trials; interrupted trials resume
from `last.ckpt` when available. It rejects changes to an executed manifest.
An attempt interrupted before its first checkpoint needs a fresh output directory.

## Controlled screening

Both screening stages use the same target-embedding groups, split seed, training
seed, batch size, epoch horizon, and optimizer settings. Source words can occur
in several partitions. Change `training.seed` independently of `data.split_seed`
when checking sensitivity to model initialization.

A source-held-out follow-up uses `data.split_by="source"`. Compare models within
each split; source-held-out and target-held-out scores answer different questions.
`model.drop_language=True` removes endpoint embeddings and all language
interactions while retaining game masks and appended graph features. This
retraining ablation is available for the baseline and residual architectures.

The primary selection criterion is reachable-distance validation MAE. R² and
distance-group MAE are secondary diagnostics. Distance-group MAE gives equal
weight to each observed distance bin; ordinary MAE gives equal weight to each
row. The bins are 0–15 and 16-or-more. Inspect their counts before interpreting
rare long-distance results. The best checkpoint within each trial minimizes
ordinary validation MAE.

### Language and objective stage

| Trial | Question |
| --- | --- |
| `baseline` | What does the established MLP achieve under this exact recipe? |
| `no-product` | Does retraining without elementwise embedding products change performance? |
| `mse` | Does penalizing large distance errors quadratically help? |
| `balanced-distance` | Does emphasizing rare training distances improve distance-group errors? |
| `distance-only` | Does the reachability objective interfere with distance prediction? |
| `residual` | Can a smaller normalized MLP match or improve the baseline? |
| `pair-mlp` | How well do projected source, target, and context representations work? |
| `pair-attention` | Does attention between those representations add value? |

The pair models form three tokens: source embedding, target embedding, and
interaction/game-context features. The context token also includes graph
features when present. Source and target share a projection, but learned role
vectors distinguish their direction. A transformer contextualizes only these
three tokens within one example. It does not process a sentence or mix examples
in a batch. `pair-mlp` receives the same projected inputs without attention.
These are input-matched experiments, not parameter-matched architecture tests.
The classifier in `distance-only` is untrained; ignore its classification metrics.

### Structure stage

| Trial | Question |
| --- | --- |
| `ns-local` | Do directed degrees and component information add useful context? |
| `ns-landmarks` | Do distances to/from fixed landmarks add useful geometry? |
| `ns-balanced` | Does distance weighting help when graph context is available? |
| `ns-residual` | Does the smaller residual network benefit from graph context? |
| `ns-pair-mlp` | Do projected representations retain useful graph information? |
| `ns-pair-attention` | Does contextualization help with both language and graph inputs? |

Each endpoint receives log-transformed incoming/outgoing degree, strong-component
size, sink/source indicators, and an identity-missing flag. A pair receives a
same-strong-component indicator. These are 13 local features.

Eight seeded landmarks come from the largest strongly connected component.
Each endpoint receives directed distances from and to each landmark, plus
finite-distance indicators. Distances use `log1p`; unreachable values use zero
with a false indicator. A directed landmark lower bound is an additional feature:

```text
lower_bound(s, t) = max(0, d(L, t) - d(L, s), d(s, L) - d(t, L))
```

The maximum includes all landmarks and only differences with finite operands.
This gives 65 landmark features and 78 features in the complete sidecar.
Numeric component IDs are used only to test equality.

Features use the complete raw or lemma graph. Row-specific lexical-field and
POS restrictions still enter the model as masks, but the graph statistics are
not recomputed for every mask. They are approximate context for filtered game
modes. Complete-graph landmark distances lower-bound distances in an edge-deleted
subgraph when the graph and endpoint identities agree. The learned prediction
itself has no lower-bound guarantee.

Known graph topology is a transductive input: it includes evaluation vertices,
but no evaluation labels or fitted evaluation statistics enter feature creation.
This measures prediction on a known dictionary graph, not transfer to unseen
graphs.

## Preparing structural inputs

Older tensor datasets contain vectors without word IDs. Preparation reads the
PostgreSQL embeddings archive using `pg_restore`, without a running database.
SHA-256 digests locate candidate vectors and exact byte comparison confirms
matches. A vector shared by multiple words stays missing; the code never chooses
an arbitrary word. New datasets should retain endpoint IDs to avoid this loss of
information. A content hash proves file identity, not the provenance of an
unknown historical encoder or graph.

Run from the repository root with the development environment installed:

```bash
# Prepare fingerprinted sidecars; graph Parquets must match the dataset's labels.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.structural_features \
  --dataset "$PWD/apps/search_agent/search/deep_learn/data/cost_approx_random_sampling_dataset_1.pt" \
  --embeddings-dump "$PWD/bootstrap/database/ml_embeddings.dump" \
  --graph-dir "$PWD/apps/search_agent/search/graph" \
  --output-dir "$PWD/apps/search_agent/search/deep_learn/data/structural_seed42"
```

Preparation saves input fingerprints, mapping coverage, endpoint IDs, landmark
IDs, feature names, and row-aligned tensors. Dataset checksums prevent attaching
a sidecar to another dataset. The language-feature matrix is not rewritten.
Cache directories must not be reused for different source files. Preparation
reads the full graph and archive and needs substantially more RAM than training.

## Building and running a queue

Use a fresh output directory for each screening recipe. Paths in a manifest must
be accessible on the machine that runs it. Transfer the tensor dataset and, for
the structure stage, its sidecars; training does not need PostgreSQL or the
embedding archive.

```bash
# Write all language-stage recipes with a fixed target split and 15-epoch horizon.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.experiment_plans \
  --stage language \
  --dataset "$PWD/apps/search_agent/search/deep_learn/data/cost_approx_random_sampling_dataset_1.pt" \
  --output-dir "$PWD/apps/search_agent/search/deep_learn/runs/language-seed42"

# Execute one trial at a time; a detached tmux session can run this command.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.experiments \
  --manifest "$PWD/apps/search_agent/search/deep_learn/runs/language-seed42/manifest.json"

# Build the corresponding structure-stage queue using the saved feature schemas.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.experiment_plans \
  --stage structure \
  --dataset "$PWD/apps/search_agent/search/deep_learn/data/cost_approx_random_sampling_dataset_1.pt" \
  --structural-dir "$PWD/apps/search_agent/search/deep_learn/data/structural_seed42" \
  --output-dir "$PWD/apps/search_agent/search/deep_learn/runs/structure-seed42"
```

Set `--accelerator cpu` for local checks. The experiment plan refuses automatic
test evaluation. After validation-based selection, `experiments --action
test-selected --name TRIAL --manifest PATH` explicitly evaluates one selected
checkpoint. Confirm promising changes with additional training seeds on the same
partition before treating a small improvement as reliable.

## Validation diagnostics

`evaluation.py` compares two copied runs using their saved validation indices and
dataset hashes. It writes predictions, errors by distance, raw/lemma mode, enabled
mask counts, and graph-identity coverage. Its bootstrap resamples whole held-out
groups rather than pretending repeated targets or sources are independent rows.
The interval is exploratory because model selection uses the same validation
rows. The module does not read test indices.

```bash
# Compare a selected graph candidate with its same-recipe language-only control.
uv run --directory apps --project search_agent python -m search_agent.search.deep_learn.evaluation \
  --baseline-dir "$PWD/apps/search_agent/search/deep_learn/runs/language-seed42/baseline" \
  --candidate-dir "$PWD/apps/search_agent/search/deep_learn/runs/structure-seed42/ns-landmarks" \
  --dataset "$PWD/apps/search_agent/search/deep_learn/data/cost_approx_random_sampling_dataset_1.pt" \
  --structural-path "$PWD/apps/search_agent/search/deep_learn/data/structural_seed42/all_features.pt" \
  --output-dir "$PWD/apps/search_agent/search/deep_learn/runs/validation-comparison"
```

## Interpreting results

Compare against a constant distance fitted on training labels and against the
same-recipe baseline. An old checkpoint with unknown training overlap is a
diagnostic reference, not a fair held-out comparison. Feature sensitivity from
zero ablation is not a substitute for retraining without that information.

Lower prediction error does not establish better route search. Before deployment,
compare success rate, expanded vertices, route length, and latency under equal
search budgets and identical game constraints. Structural candidates also need
an inference feature provider using the recorded graph snapshot and schema.
Experiment bundles do not load through the deployed baseline's plain-state-dict
loader. Full training checkpoints require matching model, objective, and data
identity. Existing exported serving weights remain usable by the serving model.
