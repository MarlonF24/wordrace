# Research directions for general WordRace search

The goal is fast, reliable routes under arbitrary dictionary-field, contextual
part-of-speech and word-form settings. A useful model must improve complete search,
fit on the shared 6 GB production host and retain the same feature meanings between
training and serving. The completed evidence is summarized in
[EXPERIMENT_HISTORY.md](EXPERIMENT_HISTORY.md).

## Establish a matched search comparison first

The recent general round did not benchmark the deployed language model. Its
unlearned control uses zero remaining-distance estimates, which produces uniform-cost
search. In unit-cost graphs this explores by path length, like breadth-first search.
Earlier profile-specific experiments used a different evaluator and different graph
inputs. Their scores cannot be compared directly with the new results.

Before selecting another architecture, compare the deployed model, zero heuristic,
current shared-graph model and an exact-distance oracle on the same regular queries.
An oracle uses exact remaining distances from reverse BFS, excluding that offline
computation from scoring latency. It establishes how much the search could gain
from an ideal heuristic under the chosen expansion budget. Audit legal returned
edges, source/target direction, score order, missing inputs and routes longer than
seven moves. Report solved fraction by true distance, first-solution time, full
request time, expansions and number of words scored. Search can keep working after
finding a route, so first-solution and full-request time measure different behavior.

A small diagnostic can also separate missing information from insufficient training:
train the same regressor on the same rows with background reference inputs and with
exact rule-filtered reference inputs. The latter is an offline diagnostic, rather
than an arbitrary-rule serving proposal. Earlier rounds changed both graph scope
and target count, so their difference cannot isolate either cause.

Choose search priorities on validation: accumulated moves plus the estimate, a
small set of increased heuristic weights, and greedy ordering by the estimate.
A stronger weight changes the preference for short paths versus reaching the goal
quickly. All comparisons must retain legal paths and measure excess route length.
There is no general guarantee that a learned estimate is a lower bound.

Also compare distance-only ordering with a small validation-selected penalty for
predicted unreachability. This uses the already trained classifier as a soft
preference. Class balancing can affect probability calibration, and the current
unseen-rule classifier makes errors. Do not remove legal candidates solely because
that classifier predicts they are unreachable.

## Train on the choices made during search

PHIL collects search trajectories and exact distance supervision, rather than
relying exclusively on random word pairs. Its full architecture uses a graph neural
network and memory of explored nodes. We can test its data-collection principle
with an ordinary regressor, without implementing that whole architecture.
[PHIL paper](https://proceedings.mlr.press/v198/pandy22a.html).

For each training target and rule set, one reverse BFS gives the exact remaining
distance for every source. Run several current search policies, record candidate
words they actually consider, and gather labels from that same distance array.
This does not require an exact search from every neighbour or any player traffic.
Mix these examples with random and long-distance examples so training retains
coverage of regions that the current policy never visits.

Initially retain distance regression and change the sampling alone. This isolates
whether the data distribution explains poor decisions. If distance error improves
but search still fails, compare ranking among words that compete in the actual
pending queue. Include the moves already spent when comparing different depths.
Sibling-only ranking would not capture those comparisons.

## Increase diversity along both rules and target words

Twelve field switches and eighteen POS switches admit a large number of combinations.
A useful training distribution samples broadly and deliberately covers sparse
settings, common settings and interactions. Uniform independent switches emphasize
medium-density masks. The current variable-density sampler covers more densities,
but only 32 mixed training families were retained, with 128 distinct initial targets.
Neither number has been established as sufficient.

A targeted scaling study should compare roughly 64, 256 and 512 mixed families at
similar total labeled-row budgets, followed by increased independent target count
for the most promising setup. Allocate fewer targets per mask to broaden coverage,
but guarantee usable evaluation targets for each assessed mask. Keep complete target
IDs separate across training, validation and final testing. Hold out entire rule
families, grouping both word forms together. Preserve evaluation under familiar
rules with new targets as well as entirely unseen rules.

Paired nested masks offer another useful constraint: permitting extra edges can only
shorten the true distance between a reachable source/target pair. Compare predictions
under restrictive and more permissive masks for the same pair. A consistency loss
could discourage contradictions. This ordering applies within one word-form setting.
The raw and base-form graphs are not generally nested.

## Add information about paths permitted by the rules

Degrees, clustering, PageRank and community membership summarize a vertex or region.
They do not necessarily reveal whether the particular route to the target survives
filtering. Adding many such statistics should follow evidence from failed-query
analysis, rather than assuming that a longer feature vector helps.

Before dismissing exact counts on speed grounds, measure their preparation separately.
The current pair lookup recomputes the target's filtered counts in every batch.
Prepare fixed-target information once per request and measure how often improved
paths cause the same word to be scored again. Query-local reuse can reduce repeated
work without changing feature semantics. It will not eliminate the cost of scanning
many previously unseen candidates, which is why the histogram comparison still matters.

The first inexpensive feature experiment is a per-word histogram of relation labels.
A label keeps dictionary field and contextual POS together, matching the current
joint filtering. Projecting that histogram through the requested mask can describe
how much of a word's connectivity remains. These are counts of labeled relations,
which can count one neighbour multiple times. Their meaning differs from exact
unique-neighbour degree. Compare quality and runtime before replacing existing counts.

A more informative, bounded experiment is to retain a few path witnesses to and from
reference words. A witness records an actual path's length and the fields/POS tags
it requires. At prediction time, a bit-mask check decides whether the current rules
permit that path. Compatible source-to-reference and reference-to-target witnesses
supply evidence of a complete legal route. Shared-graph distances still supply
information about the graph containing every permitted edge.

This direction has direct literature support. Bonchi et al. study distances restricted
to selected edge labels and retain useful combinations of required labels, addressing
the exponential number of possible constraints. Hassan et al. study shortest paths
on subgraphs selected by labels using partitioned subpaths. Their cross-query cache
is not required for the proposed fixed-size witness-feature experiment.
[Distance oracles in edge-labeled graphs](https://openproceedings.org/EDBT/2014/paper_269.pdf),
[Graph indexing over dynamic subgraphs](https://www.cs.purdue.edu/homes/aref/papers/sigmod2016.pdf).

A bounded witness table would be an adaptation requiring directed-graph tests, not
an exact implementation of those indexes. A missing witness means unknown, not
unreachable. Each retained path must use concrete joint relation labels so that
alternatives on one edge cannot be mixed incorrectly. Limiting witnesses sacrifices
coverage while preserving validity of the paths that remain.

Memory must be budgeted before construction. For one million vertices, eight
references, two directions, two word forms and two eight-byte witnesses per entry,
the arrays alone require about 488 MiB. This excludes background arrays, adjacency,
word lookup and model working memory. Start with a smaller graph/reference count,
measure useful-path coverage and construction cost, then decide whether to scale.

## Keep classical regression as a primary baseline

The existing profile-specific experiments already made gradient boosting competitive.
On the new general inputs, start with histogram gradient boosting using squared-error
and absolute-error objectives, plus a regularized linear model as a cheap control.
Extra Trees is secondary because the earlier comparison had worse latency. Use the
same training rows and target-held-out stopping set for every model. Select models
by search success and runtime rather than distance error alone.

Published tabular benchmarks support taking boosted trees seriously, without proving
that trees will win on WordRace. Their conclusions concern particular datasets and
budget regimes. Our graph features, arbitrary masks and route-search objective need
their own comparison.
[Grinsztajn et al.](https://arxiv.org/abs/2207.08815),
[scikit-learn histogram boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).

## IQE is a justified structured-distance experiment

An interval quasimetric embedding, or IQE, represents directed distances. It permits
different distances from A to B and B to A, gives zero distance from a representation
to itself, and obeys the triangle inequality. These are useful properties of shortest
path distance on reachable directed pairs. A finite head still needs a separate
classifier for unreachable pairs.

The authors provide the official `torchqmet.IQE` PyTorch component. Their experiments
include a directed web graph with approximately 685,000 vertices and 7.6 million
edges, making this a more relevant architecture candidate than an arbitrary increase
in transformer size. This evidence does not establish effectiveness under WordRace
rule filtering or its bounded search budget.
[IQE paper and experiments](https://www.tongzhouwang.info/interval_quasimetric_embedding/),
[official implementation](https://github.com/quasimetric-learning/torch-quasimetric).

`models.quasimetric.IQEDistanceModel` uses one shared deterministic encoder
f(word_features, rules) for both endpoints. For each fixed rule set, the same word
has the same representation in every pair. Per-word language and graph inputs may
be included. Pair-dependent similarity scores, same-component flags and pair bounds
are excluded from the distance encoder. Separate source/target encoders, dropout
between the endpoint calls or arbitrary corrections after IQE would undermine the
intended structural guarantee. Reachability is predicted separately.

The dependency is pinned to official commit
`0365394d4ecbd614f38775787af724d8b142c9d2`. The package defaults to `maxmean`, a
learned convex combination of component maximum and mean. `sum` is a useful second
controlled setting. Latent width must be divisible by the number of coordinates
per component. Use the library implementation rather than rewriting the interval
union calculation.

The official component passes CPU forward/backward checks in this environment.
Its TorchScript implementation emits a warning about support under Python 3.14.
GPU behavior, CPU serving latency and production ARM loading still require checks.
The integrated model is an experimental candidate, not an already trained improvement.
Compare a shared-endpoint MLP against IQE on identical endpoint inputs to distinguish
the structured head's value from the change in inputs. Do not spend a large tuning
budget before establishing search gains.

## Keep NLP changes targeted

The weak incremental value of current language vectors does not establish that
all language information is useless. A word's name encoded by a sentence model
can differ from a representation of its dictionary definitions and senses. If
failure analysis finds a semantic distinction missing from graph inputs, compare
an embedding of the actual entry text against the existing word vector using the
same training rows and graph features. Account for offline encoding cost, stored
vector size and serving latency.

A pair transformer can learn interactions between the two representations, but
it cannot recover every rule-filtered connection absent from its inputs. It also
changes each word's representation depending on its partner. Such pair-dependent
representations should therefore be a separate ordinary regression comparison,
rather than being placed before IQE while claiming its global distance properties.
Language re-encoding and larger transformers are lower priorities than the matched
search audit, data distribution and rule-sensitive path information.

## Collide needs a different objective

Regular distance to the opposite root is a weak proxy for meeting anywhere. In the
current validation, shared-graph directed heuristics substantially reduce Collide
success relative to zero heuristic. Their opposite-root bias can also make lane
selection unbalanced. Better ordinary distance regression alone may preserve this
failure.

First compare balanced lane expansion with the current score-based lane selection
on fixed Collide queries. An eventual learned policy should condition on what the
opposite lane has discovered. For a fixed opposite discovered set T with known
path costs g(t), a useful reference value at candidate v is
min over t in T of d(v,t) + g(t). A multi-source reverse shortest-path computation
can label that fixed snapshot. The set changes during search, so training and serving
must explicitly represent that state rather than treating this as a static pair score.
This is a proposed objective requiring experiments, not an established Collide oracle
for the complete changing search process.

Do not assume the minimum combined distance to any meeting vertex is itself a
quasimetric on the two roots. It can violate the triangle inequality on directed
graphs. IQE is therefore primarily a regular-distance experiment. Any combined model
would need an explicit mode/state input and separately assessed outputs, while still
serving every valid field/POS mask through one configured model.

## Order of the next experiments

1. Establish matched production-model, zero and oracle comparisons. Diagnose regular
   failures and the Collide lane-selection/objective mismatch.
2. Compare boosting and a small MLP on current inputs, using the same evaluator.
3. Test broader masks/targets and search-derived examples with fixed model capacity.
4. Test inexpensive relation histograms and a bounded path-witness prototype. Measure
   feature preparation and RAM alongside search quality.
5. Compare the shared-endpoint MLP and official IQE head on the best feasible inputs.
   Revisit language features only when their incremental value survives this comparison.

Freeze selection before final-test access. Use target-grouped uncertainty estimates
and separate rule/cohort results. Select on regular and actual Collide performance,
path length, latency and resource limits. A rules-only winner is evidence that the
word-specific guidance did not help that comparison, not a successful learned model.
