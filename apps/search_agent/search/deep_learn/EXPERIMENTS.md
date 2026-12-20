# Model experiments

The experiment round compares feature sets, neural architectures and classical regressors under the same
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
  --root /path/to/experiment --inputs /path/to/input-round \
  --previous /path/to/completed-round \
  --teacher /path/to/completed-round/confirmation/shared32-seed42/candidate_model.pt \
  --baseline /path/to/exact-deployed-model.pt
```

`--mode prepare` stops after dataset preparation. To fit one saved `FitRecipe`,
run `python -m search_agent.search.deep_learn.training.fit --recipe recipe.json`. `--mode serve-check` reloads the exported candidate in
a separate process to measure loading and memory. Run `--help` for resource budgets.
Individual training remains available through `training.runner` and classical tree
training through `training.trees`. Their Pydantic settings define the accepted inputs.

## Data and selection

1. `data.route_examples` freezes standard, single-field, single-POS and randomly
   mixed rule cases. Defaults produce 678 configurations, including both word
   forms. Validation and final-test masks are disjoint from training masks.
2. A target pool of 512 new dictionary words excludes the preceding round's
   targets. Sampling includes multiword entries and words without language vectors.
   Reverse breadth-first searches supply exact distance and reachability labels.
   Random, distance-balanced and legal-next-word examples remain distinguishable.
   For selected targets, actual teacher-search candidates replace some random rows.
3. Whole target IDs enter separate training, validation and final-test partitions.
   Candidate fits share these partitions. Matched-volume ablations isolate the
   contribution of the examples collected from teacher searches.
4. Thirty-seven screening fits compare residual and dense neural networks,
   independent word encoders, attention, IQE, histogram boosting, Extra Trees and
   ridge regression. Features include background reference distances, exact local
   counts, counts by field/POS, compatible stored paths and language vectors.
5. Validation searches retain model-family diversity, then compare six regular
   search policies and six Collide policies. Policy choices belong to each model's
   manifest. Both modes use the same fitted model, with their own search settings.
6. Three selected recipes are confirmed with fitting seeds 42 and 84. Validation
   success, route length and CPU time select a fixed seed-42 candidate before any
   final assessment. Final tests use held-out targets and rule combinations.
7. Complete bundles are exported for the three seed-42 finalists. Frozen
   validation queries are prepared for resource-limited production ARM checks.
   These checks use the live database and leave the running application unchanged.

Named rule cases are assessment samples. They do not restrict runtime requests.
The saved `inputs.json`, recipes and split indices specify the exact populations
and settings of each round.

## Search evaluation

`evaluation.search` uses the production `GeneralizedShortestPathSearch` with
memory-backed legal links. All compared scorers receive the same expansion budget
and soft wall-time limit. An unlearned uniform-cost scorer provides a control.
The path-cost ceiling is above the expansion budget so routes longer than seven
moves remain eligible. An initial engine audit includes the exact deployed weights,
the previous graph model and an exact-distance oracle. The oracle must solve at
least 95% of its reachable queries before preparation and fitting proceed.

Regular search follows directed moves from source to target. Collide expands
outgoing moves from both roots to find a shared meeting word. Its exact reference
answer is the minimum combined distance from the two roots to any common outgoing
descendant. This assesses the actual two-lane engine.

Reports separate known rules and unseen rules, using targets held out from fitting. Query files retain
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
| `engine-audit/`, `policy-comparison.csv` | Engine controls and validation comparisons of search settings. |
| `production-candidates/`, `production-cases.json` | Three complete bundles and frozen live-database benchmark queries. |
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
