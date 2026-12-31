# Model experiments

How often can WordRace find a route before search runs out of time or reaches
the limit on how many words it can explore? This experiment trains seven
models on the same examples. Each estimates whether one word can lead to
another and how many moves that would take. To choose between them, the
experiment also runs real searches.

The run saves two models for further evaluation. It leaves the search API
and its configured model unchanged.

## Run the suite

Use a Linux machine with the search agent's Python environment and a working
GPU setup for training. The suite reads the available memory and CPU limits
from Linux. By default it checks for 32 GiB of free space before starting
certain stages. The entire run can need more space than that.

Choose a writable input directory. These files must describe the same dictionary.

| Path inside the input directory | What it supplies |
| --- | --- |
| `resources/graph/nodes.parquet` | The word assigned to each number in the graph |
| `resources/graph/edges.parquet` | Links between those words and the rules that allow each link |
| `resources/graph/graph.json` | The information used to verify both files |
| `resources/vertex_embeddings.npy` | Numbers describing each word's meaning. Row 42 must describe word number 42 in the graph. |

The suite saves reusable graph measurements under `data/` in that directory.
Choose a separate output directory for `--root`. Use absolute paths because
workers share files through links between directories.

Run the following command from `apps/` with the search agent's environment
active. Use a clean checkout so the recorded Git commit identifies the code
that produced the results. Replace both example paths.

```bash
# Use up to eight workers. The suite can use fewer if memory or CPUs are limited.
python -m search_agent.search.generalised_search.scoring.heuristic.learned.experiments.training_suite \
  --root /path/to/experiment --inputs /path/to/inputs \
  --source-revision "$(git rev-parse HEAD)" --workers 8
```

The output directory contains `suite-settings.json` and `status.json`.
The latter tells you which stage started. Look for a successful exit and
`complete.json` in the output directory to confirm that assessment and
packaging finished. Keep the package versions, CUDA setup and exit status
with the run logs.

If a run stops, keep the same inputs, source files, environment and settings
to reuse completed groups of examples. Use a new output directory when the
experiment changes. To train just one model from an existing recipe, run
this command from the same directory.

```bash
# The recipe specifies both the training data and where to save the model.
python -m search_agent.search.generalised_search.scoring.heuristic.learned.training.fit \
  --recipe /path/to/recipe.json
```

## Data and model selection

A **rule family** specifies which dictionary sections and parts of speech a
game allows. For example, a family might allow nouns in definitions. The
experiment keeps that family together whether players follow the displayed
word or its lemma, and whether search follows links forward, backward or
in both directions. This keeps a rule reserved for testing out of training,
even when the direction changes. The models must still accept any valid
combination of game rules. See [how the model represents a game](README.md#concepts-and-inputs).

1. **Measure the graph.** Prepare one set of measurements for displayed
   words and one for lemmas. Both use the full dictionary. If a game
   allows only definitions, search must obey that restriction while the
   model still uses the measurements it learned from.
2. **Train a small model to guide data collection.** This model, called
   the teacher, uses the graph alone. Its examples cover 128 targets, 32
   mixed training families and eight families reserved for each evaluation
   stage. Its network has width 128 and one residual block. Training runs
   for at most 64 epochs.
3. **Collect the examples for comparison.** Exclude the teacher's targets
   and choose 512 others. Use 256 mixed training families and reserve 16
   families per evaluation stage. For 16 targets per rule, record words
   that search considers with the teacher's help. To find the correct
   answers, work backward from each target one move at a time. This also
   gives answers for words that lack a vector describing their meaning.
4. **Train seven models.** Four use decision trees and three use neural
   networks. They share the same examples and division of target words
   between training and evaluation. The comparisons test how much it helps
   to know about words near the target, use word vectors or teach a model
   to rank possible next moves.
5. **Choose two finalists.** The suite reports prediction accuracy and runs
   regular searches with a fixed target. It ranks models by how often they
   find a route, then by how many extra moves they take, then by how long
   the slower searches take. The last measure uses the 95th percentile.
6. **Test both game modes.** Use 96 targets outside the comparison dataset
   and previously unused rule combinations. In Collide, both paths must
   reach the same word. The default Collide policy alternates sides and
   orders paths by moves already taken, so these runs do not measure the
   effect of learned predictions on Collide. The suite also repeats some
   regular searches one at a time to measure the delay for a single query.

## Outputs and interpretation

| Directory under `--root` | What to look for |
| --- | --- |
| `bootstrap/` | Examples, recipe and trained teacher |
| `production/` | The larger dataset shared by all seven models |
| `comparison/` | Recipes, training logs, validation reports and the decision in `selection.json` |
| `comparison/fresh-routes/` | Results on the new words and rules for both game modes |
| `comparison/serving-candidates/` | The selected models with their search settings and the graph files they need |

After assembling the datasets, the suite removes redundant copies made by
workers. It keeps results for individual rule cases and the information
that identifies which examples went into each dataset.

Before deploying a model, compare the success rate on solvable cases,
extra moves, words explored, time to the first solution, total time,
model loading time and memory use. Run both game modes on the intended
host with rules that training never saw. Configure one model and preserve
the meaning of each input when the API uses it.

## Compare search policies

To test the effect of one setting, give two copies of the same fitted
model different names and run them together. For example, suppose a path
has taken two moves and the model predicts three more. With a weight of 1
the A-star score is 2 + 3 = 5. With a weight of 2 it is 2 + 2 × 3 = 8.
A lower score gets an earlier turn. Increasing the weight gives the model
more influence over which path search tries next.

This example belongs in a script that already has an `EvaluationCandidate`
called `candidate` and the completed run's `ModelComparisonSettings` called
`settings`. Call it from the script's `if __name__ == "__main__"` block so
worker processes can import the script without starting another run.

**Use a new report directory for each comparison.** The `name` argument to
`assess` selects a directory under `settings.root`. If a case already has a
result there, the worker reads that result and skips the search.

```python
from search_agent.db import GameMode
from search_agent.search.contracts import SearchPolicy
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.model_comparison import (
    assess,
)

# Keep the fitted weights and the Collide settings. Use the same A-star
# defaults for both regular searches except for the weight under test.
variants = []
for weight in (1, 2):
    regular = SearchPolicy(heuristic_weight=weight)
    policies = candidate.search.model_copy(update={"regular": regular})
    variants.append(
        candidate.model_copy(
            update={
                "name": f"regular-weight-{weight}",
                "search": policies,
            }
        )
    )

# Partition 1 is for validation. Save the final test cases for after selection.
report = assess(
    variants,
    settings,
    partition=1,
    name="regular-weights-1-and-2",
    modes=(GameMode.REGULAR,),
)
```

Leave `is_admissible` and `is_consistent` false unless you can establish
the guarantees in [BoundHeuristic](../heuristic.py) for every relevant
word and game rule. For example, an admissible estimate cannot exceed the
true remaining cost. That must hold even after adding penalties or filling
in missing predictions. Increasing the weight above one can break that
guarantee. A false claim can make search miss a shorter route or fail to
find any route. The current search reopens improved paths even when the
caller declares the estimates consistent.

Compare failures, route lengths, words explored and scored, and the time
spent preparing inputs and running the model. Choose the weight using
validation results before opening the final test results.
