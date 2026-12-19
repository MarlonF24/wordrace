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
| `graph_features.py` | Precompute exact-profile graph measurements and gather pair features during generation and inference. |
| `experiment_plans.py` | Build small screening plans from named hypotheses. |
| `experiments.py` | Execute a plan sequentially and summarize validation results. |
| `evaluation.py` | Compare selected runs on saved validation rows and explain error patterns. |
| `profile_data.py` | Generate labeled examples for actual game profiles, retaining word IDs and paired next-word choices. |
| `profile_plans.py` | Define matched model comparisons and the budgets for the complete profile round. |
| `profile_round.py` | Coordinate screening, confirmation, frozen selection, final assessment and separate generalization checks. |
| `profile_evaluation.py` | Preserve prediction/query evidence and compare errors, search outcomes and uncertainty. |
| `route_evaluation.py` | Run bounded searches with reusable CPU feature lookup and separately time the compiled igraph reference. |
| `tree_baseline.py` | Fit boosted-tree controls using graph properties, rule flags and scalar language similarities. |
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

## Representative-profile round

`profile_round` compares models on explicitly named game profiles, including the
default definitions-only profile. Labels and graph measurements use the same
filtered directed graph. A graph index stores degrees, strong-component membership
and directed landmark distances once; inference gathers array rows for each pair.
`graph_features` defines their shared column order, including which values belong
to the source token, target token and shared pair context.

Preparation uses all eight combinations from `profiles.game_profiles`: raw/base-form
links, definitions/all fields, and normal/collide POS restrictions. Its labels are
directed source-to-target distances. These labels support normal navigation and
diagnostics under collide's edge restrictions. The two-lane meeting objective
requires its own training labels and benchmark.

### Data and partitions

The default recipe creates 524,288 rows: 1,024 target words × 64 rows × eight
profiles. Target words have an incoming link in the default definitions/base-form
graph. Every endpoint has a finite archived embedding and a single-word dictionary
key. The original embedding encoder's identity remains unrecorded; the cache and
graph files have content hashes.

For each target/profile, one reverse BFS labels every possible source. The saved
examples contain three distinct source populations:

- Half sample eligible source words uniformly, excluding the target itself.
- A quarter first sample an observed distance, then sample a source with that distance.
- A quarter compare two legal next words from one sampled parent: one with minimum
  distance to the goal and one other neighbour. Parents with no eligible neighbours
  contribute separately marked random fallbacks. A single-neighbour parent produces
  a tied comparison, which contributes no ranking loss.

`ExampleMetadata` records endpoint IDs, profile/cohort IDs, comparison row indices
and the parent shared by each comparison. New endpoint partitions group by these
IDs. Historical datasets without this metadata continue to group by vectors.
Training comparisons are restricted to training rows, including during a
source-held-out run. Ranking compares reachable choices with unequal distances;
reachability classification covers all rows.

`ready.json` is written after all artifacts are complete. Preparation resumes from
completed profile shards when recipe, code and input hashes match. The manifest
records graph/vector contents; it cannot establish the historical encoder's identity.
The default output includes local features, eight-landmark features, 32 distributed
landmarks, and a matched random-landmark control.

```bash
# Generate profile shards and reusable graph indexes without a running database.
python -m search_agent.search.deep_learn.profile_data \
  --graph-dir /experiment/resources/graph \
  --embeddings /experiment/resources/vertex_embeddings.npy \
  --output-dir /experiment/data

# Run the fixed experiment sequence after preparation completes.
python -m search_agent.search.deep_learn.profile_round --root /experiment
```

### Comparisons and selection

The initial queue has 13 neural recipes: language controls, local graph properties,
eight/32 distributed landmarks, random landmarks, shared-context attention,
endpoint attention, separate source/target projections, two ranking variants,
distance-category prediction and a graph-only model. Their maximum horizon is
20 epochs, with validation-based early stopping. Three boosted-tree controls vary
landmark count and maximum tree size. Trees receive scalar language similarities,
rule flags and graph measurements.

Each neural checkpoint minimizes reachable-distance validation MAE. Family selection
then considers actual bounded validation searches. Models are evaluated with both
distance alone and a soft penalty of up to three move units for predicted
unreachability. This penalty changes priorities while preserving every legal move.
Graph-derived landmark proofs can safely exclude some unreachable states in the
separate `alt-certified` control.

The two best neural search families, the best distance family and the language
baseline enter confirmation, with duplicates removed. Every family receives seeds
42 and 84 and up to 40 epochs. Selection averages the two seeds' validation search
outcomes, gives equal weight to each profile/cohort, and breaks ties by route excess
and latency. The chosen family exports its prespecified seed-42 checkpoint.
`selection.json` also records the chosen scoring policy. The final candidate list
is frozen before final-test predictions or routes are evaluated.

Source-held-out and rule-held-out follow-ups compare the control with the selected
family under their own partitions. Their scores answer separate generalization
questions and cannot change the primary selection.

### Reading the results

| Artifact | Meaning |
| --- | --- |
| `round-settings.json`, `training-code.json` | Frozen budgets and fingerprints of the Python modules used by the round. |
| `screening/`, `trees/`, `confirmation/` | Recipes, logs, status, fitted models and validation metrics. |
| `validation-predictions/`, `confirmation-predictions/` | Prediction errors and reachability scores on validation rows. |
| `validation-routes/`, `confirmation-routes/` | Query outcomes under equal expansion and soft time budgets. |
| `selection.json` | Validation-based family, scoring policy and final-test candidate list. |
| `final-results/REPORT.md`, `comparison.png` | Final prediction/search comparison and distance calibration plot. |
| `final-results/test-predictions/` | Row-level final-test predictions, counts/errors by profile/cohort/distance, and paired MAE intervals. |
| `final-results/test-routes/` | Validated paths' lengths, work counts, failure reasons, timings and paired success intervals. |
| `generalization/` | Separate source/rule-held-out validation comparisons. |
| `data/embedding_audit.json` | Exact vector reuse, example word pairs and vector norms. |

The Python BFS control uses the same heap engine as learned candidates. The compiled
igraph reference runs unrestricted and is timed separately. Timings include CPU
feature assembly, scoring and queue operations; graph/model loading, database access
and HTTP are outside the measurement. Expansion and soft time limits have separate
failure statuses. A found path is checked against the exact filtered graph.

Prediction and query tables retain their source cohorts. Random-source results
describe the stated generator population; human gameplay frequencies require a
separate sample. Paired bootstrap intervals resample complete target words,
preserving dependence between repeated targets. Search intervals pool reachable
queries; family selection uses equal profile/cohort weighting. Validation intervals
are exploratory because validation also supports model selection.

### Detached execution

`scripts/prepare_profile_round.sh` runs preparation from a frozen
`preparation-source/apps` snapshot. `scripts/run_profile_round.sh` installs the
locked development environment from `source/apps/search_agent`, waits for successful
preparation, and runs the full sequence. Both receive the experiment directory and
provisioned Python executable as arguments and record exit statuses. Run each script
inside tmux. Preparation/training source archives and runtime versions remain beside
the reports. Reuse an unchanged source snapshot when resuming an existing round.

`scripts/collect_profile_round.sh REMOTE_ROOT LOCAL_RESULTS [HOST]` waits for the
remote exit status and copies reports, prediction artifacts, model bundles, source
archives and the selected full checkpoint. Datasets, graph indexes and other trial
checkpoints remain on the server. Collection also retrieves diagnostics after a
failed run; `collection-exit-status` records whether collection completed successfully.
