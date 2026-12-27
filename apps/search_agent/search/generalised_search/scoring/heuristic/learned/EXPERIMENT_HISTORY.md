# Findings retained from completed experiments

This record preserves conclusions while detailed evidence and model weights live
in compressed archives. Results from different datasets, graph inputs or search
engines are separate comparisons. Percentages below do not establish superiority
over the production model.

## Language inputs and graph measurements

The early dense language model established a working training and serving path.
Later experiments added distances to/from reference words, degrees and strongly
connected components measured within eight named rule configurations. These
configuration-specific inputs substantially improved prediction and search within
those graphs. They cannot serve arbitrary settings through that same lookup design.

On one completed validation comparison, directed attention solved 83.1% of reachable
queries averaged across rule/source groups. Squared-error gradient boosting solved
80.2%, the original larger boosted tree 74.1%, and one graph-only neural seed 73.4%.
Extra Trees achieved 66.4%, ridge regression 48.3%, and spline/ridge 38.2%. These are
validation results using configuration-specific graph measurements. They are useful
architecture evidence, rather than candidates for unrestricted production release.

Compact graph-only networks offered a useful size/speed tradeoff. Their mean
validation result across two fitting seeds was about 79.8%, with a seed range of
77.3–82.3%. Fresh-target assessment gave a different, lower result. Population,
seed and graph scope must accompany any quoted score.

## Shared background graphs and arbitrary rule settings

The general-round experiment uses two unrestricted background graphs, raw and
base-form, together with the requested field/POS flags. Some candidates add exact
counts of neighbours permitted by those flags. It uses 47 training rule families,
including 32 randomly mixed families, plus eight distinct validation families and
eight distinct final-test families. Each family has both word forms. Initial data
uses 128 distinct targets, compared with 1024 in the earlier profile round.

All eight screening and four confirmation fits completed successfully. Completed
validation distance error for the shared-32-reference model is about 0.75 moves on
new targets under familiar rules and 1.39 moves under unseen rules. The rules-only
control has errors around 1.61 and 2.10 moves respectively. Adding local counts or
language attention reduces unseen-rule error modestly in screening, to about 1.32
and 1.31 moves. Those differences require search evaluation and fitting-seed checks.

At 500 expansions, completed confirmation has the following equal-rule-case means:

| Scorer | Familiar regular | Unseen regular | Familiar Collide | Unseen Collide |
| --- | ---: | ---: | ---: | ---: |
| Uniform-cost control | 46.2% | 44.1% | 99.6% | 88.9% |
| Shared-32 graph, seed 42 | 48.1% | 44.6% | 59.6% | 54.1% |
| Shared-32 graph, seed 84 | 48.1% | 43.7% | 66.9% | 51.9% |

Uniform-cost control means zero heuristic scores. Search prioritizes moves already
taken. It is not a fitted tree. These benchmarks use the production Python search
engine with memory-backed edges and a soft two-second limit. They exclude HTTP and
PostgreSQL. They do not compare against the deployed language model.

The completed final-test assessment on held-out targets shows a larger regular
search gain than validation: shared-32 seed 42 achieves 58.3% versus the uniform-cost
control's 47.5% under familiar rules, and 49.0% versus 37.3% under unseen final-test
rules. These are equal-rule-case means. On Collide the corresponding graph/control
figures are 70.4%/99.7% and 49.4%/57.0%. The final-test observation improves the case
for the regular heuristic while preserving the need to fix the Collide objective.
It must not be used to retroactively change the frozen validation selection.

The automatic selection chose a rules-only candidate because it avoided the large
Collide regression. That model offers no word-specific guidance and is not a useful
learned replacement for uniform-cost search. An exported bundle is an assessment
artifact, not a deployment approval. The round completed successfully, including fresh-target assessment. On those
fresh targets, shared-32 solved 45.3% of reachable regular queries versus 36.4% for
the uniform-cost control, averaged equally across settings. Collide was 54.1% versus
74.5%. The graph model's mean per-setting p95 time was about 380 ms, versus 77 ms
for the regular control. This is a useful quality gain with a substantial CPU cost.
The complete evidence remains under `runs/general-round`.

A serving memory check launched from the large experiment process initially reported
an inherited 14 GB peak. Repeating the check through an independent SSH process
reported about 1177 MiB for the selected rules-only package. That is not a memory
measurement of the shared-graph model. Future Linux checks read the current program's
`VmHWM` counter instead of `getrusage` to avoid that inherited-peak ambiguity.

## What the evidence supports

- Graph information is useful. Its scope matters: unrestricted background distance
  can conceal shortcuts removed by the requested rules.
- The current exact local counts add considerable feature-preparation time. Better
  distance error alone does not justify their serving cost.
- Increasing neural capacity or adding language attention has not produced a clear
  practical improvement in this general round.
- Classical boosting remains competitive on useful graph features. The general round
  has not yet tested classical models on its arbitrary-rule inputs.
- Regular directed-distance training does not establish a good Collide strategy.
  Collide seeks any common outgoing descendant, and its moving search frontier matters.
- Training-target count, rule diversity, graph scope and search engine all changed
  between rounds. This was not an isolated architecture comparison.
- No matched direct benchmark establishes whether the general models beat production.

## Storage and provenance

Local completed runs are compressed under `runs/archive/`. Server archives are under
`/local/s4501020/wordrace-archive/`. Each archive has an inventory and a verification
record. Retained files include reports, plots, metrics, configurations, available
source snapshots, query-level evidence and portable model weights. Large generated
arrays, redundant training checkpoints and obsolete profile-serving table copies
are removed. These evidence archives are not complete resumable training directories.

The active `wordrace-general-round`, original graph/vector resources, unrestricted
background indices and Python environment remain available. Archived run scripts
can reference paths that no longer exist. Existing weights can be loaded for analysis,
but regenerating their features requires their recorded graph scope and source.

See [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) for the next comparisons and the
reason each addresses a specific limitation.
