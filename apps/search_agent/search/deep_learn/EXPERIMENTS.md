# Model experiments

The experiment round compares feature sets and neural architectures under the same
labels and target partitions. Every candidate accepts arbitrary dictionary-field,
part-of-speech and word-form settings. The meaning of the inputs is defined in
[README.md](README.md#concepts-and-inputs).

## Prepare and run

The input directory contains corrected graph Parquets under `resources/graph/`,
vertex-aligned language vectors at `resources/vertex_embeddings.npy`, and existing
unrestricted graph indices at `data/normal-all-raw/index.npz` and
`data/normal-all-lemma/index.npz`. These indices must have been built from the same
graph snapshot. `cached-index-provenance.json`, when present, is checked against
the source hashes.

From `apps/`, with the search-agent Python environment active:

```bash
# Use a fresh output directory for this experiment's data and frozen settings.
python -m search_agent.search.deep_learn.experiments.round \
  --root /path/to/experiment --inputs /path/to/input-round
```

`--mode prepare` stops after dataset preparation. `--mode fit --trial recipe.json`
runs one saved `FitRecipe`. `--mode serve-check` reloads the exported candidate in
a separate process to measure loading and memory. Run `--help` for resource budgets.
Individual training remains available through `training.runner` and classical tree
training through `training.trees`. Their Pydantic settings define the accepted inputs.

## Data and selection

1. `data.route_examples` freezes standard, single-field and randomly mixed rule
   cases. Both word forms of each held-out field/POS combination stay outside
   training. Validation and final-test rule families are also disjoint.
2. A reverse breadth-first search from each target labels every possible source.
   Half of the retained examples use ordinary random sources. A quarter sample
   across observed distances, so long routes remain represented. A quarter compare
   legal next-word choices from a shared parent. The sampling group is saved per row.
3. Whole target IDs enter separate training, validation and final-test partitions.
   The same partition seed is used across model comparisons and fitting seeds.
4. Eight screening fits compare rule flags alone, eight/32 reference words, exact
   filtered local features, larger network capacity, language vectors and attention.
5. Validation searches select two model families. Each is confirmed with fitting
   seeds 42 and 84 under the longer training budget. Search success, route length
   and CPU time determine selection. The deployed candidate uses fixed seed 42.
6. After selection is frozen, final evaluation measures held-out targets/rules and
   an additional independently sampled set of fresh targets. The candidate is
   exported with the feature assets needed to reproduce its inputs.

Named rule cases are assessment samples. They do not restrict runtime requests.
The saved `inputs.json`, recipes and split indices specify the exact populations
and settings of each round.

## Search evaluation

`evaluation.search` uses the production `GeneralizedShortestPathSearch` with
memory-backed legal links. All compared scorers receive the same expansion budget
and soft wall-time limit. An unlearned uniform-cost scorer provides a control.
The path-cost ceiling is above the expansion budget so routes longer than seven
moves remain eligible.

Regular search follows directed moves from source to target. Collide expands
outgoing moves from both roots to find a shared meeting word. Its exact reference
answer is the minimum combined distance from the two roots to any common outgoing
descendant. This assesses the actual two-lane engine.

Reports separate known rules, unseen rules and fresh targets. Query files retain
the source sampling group. A deliberately distance-balanced population is useful
for stress testing and does not estimate the natural frequency of gameplay routes.
A bounded search failure means no route was found within the budget. It does not
establish that no legal route exists.

CPU latency excludes PostgreSQL and HTTP. University measurements do not establish
production ARM latency. `serving-check.json` measures a fresh model load and peak
resident memory. Public prediction timings are recorded for graph-only candidates.
Language candidates also require database-inclusive checks on the production host.

## Outputs and existing results

| Output | Contents |
| --- | --- |
| `REPORT.md` | Summaries and links to completed assessments. |
| `*-predictions/summary.csv` | Distance error, residual spread and reachability classification. |
| `*-predictions/prediction-spread.png` | Mean prediction and 10th–90th percentile spread at each exact distance. |
| `*-routes/search-comparison.png` | Mean success, variation across rule cases and CPU latency. |
| `*-routes/queries.parquet` | Per-query outcomes, budgets, lengths, sampling groups and exact answers. |
| `recipes/`, `screening/`, `confirmation/` | Frozen settings, weights, fitting logs and checkpoints. |
| `final-selection.json` | Selection decision recorded before final assessment. |
| `serving-candidate/serving.json` | One model and checksummed background/adjacency assets. |

Existing server jobs execute their own frozen source. They may retain earlier
module names in commands and logs. Their tensor/JSON artifacts remain readable.
To resume those jobs, use the matching frozen source. Dataset generation records
source hashes, so regenerating or resuming an old dataset with changed code is
intentionally rejected. Local cleanup does not alter source archives or results.

Earlier experiments using graph measurements specific to named configurations
establish results within those graphs. Changing to unrestricted background inputs
requires retraining. Existing version-1 weight metadata remains supported for
analysis through `models.legacy`, without retaining the old experiment launchers
or a second production serving path.
