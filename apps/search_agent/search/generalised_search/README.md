# How search finds a meeting word

Start with [the two API examples](../../README.md#try-both-game-modes).
The search engine solves the same problem in both cases. It looks for
a word that it can reach from each endpoint. [assembly.py](../assembly.py)
chooses which direction to follow and how to interpret the resulting paths.

| Search constructor | Start side | Target side | How to use the result |
| --- | --- | --- | --- |
| `one_way()` | Follow clicks | Stay at the target | Return the start path. |
| `directed()` or `bidirectional_uniform_cost()` | Follow clicks | Find words that link here | Reverse the target path and join the two at their shared word. |
| `collide()` | Follow clicks | Follow clicks | Keep both paths in the order found. |

Suppose the two paths are `dog → pet` and `cat → pet`. Looking backwards
from cat establishes that **pet links to cat**. Looking forwards from
cat establishes that **cat links to pet**. Only the first observation
lets us finish a regular race by moving from pet to cat.

## Follow one turn

1. [algorithm.py](algorithm.py) chooses a side. Each side has a **frontier**,
   which keeps the paths we have found from one endpoint and a queue of
   words to explore. Both sides know their starting words at cost zero.
2. [frontier.py](frontier.py) takes the lowest scores from that queue.
   `batch_size` limits how many words it takes. `None` allows the whole queue.
   A **reader** lists the legal steps from those words. Reading one word
   counts as one expansion even when it provides no new moves.
3. For each new path, keep it if it costs less than any previous path to
   the same word and fits the cost limits. A `SearchNode` stores the word,
   cost, number of steps and a link to the previous node. Following those
   links gives us the whole path without copying it on every step.
4. Check whether the other side has reached the same word. Add the costs.
   Report a new best answer **before** waiting for more scores so we can
   still return it if the timer expires during scoring.
5. The **scorer** ranks paths worth extending. Insert them in the queue.
   If a cheaper path replaced a previous one, its old queue entry is
   already gone. With a queue size limit we discard the worst remaining
   scores, but keep the corresponding paths in `best_by_word` for meetings.

A discarded word only reenters the queue if we find a strictly cheaper
path to it. This can prevent us from finding a route. Likewise, stopping
after `max_solutions` improvements can miss a shorter path. `None` lets
search keep improving until another stopping rule applies.

## Which word goes first?

The scorer chooses a word **within** a side. Write `g` for the cost spent
reaching it and `h` for the estimated cost to the other endpoint.

| Ordering | Lowest value goes first |
| --- | --- |
| Breadth first | Number of moves so far |
| Uniform cost | `g` |
| Greedy | `h` |
| A-star | `g + weight × h` |

`PathMetricsScorer` needs only cost and depth. `HeuristicScorer` prepares
estimates for the opposite endpoint under this side's rules. A zero weight
in the weighted formula lets the scorer skip the estimate. A score stays
fixed while the path is queued. A scorer can still read the current state
of both sides through `FrontierView` when ranking new paths.

The choice of **side** is separate. For example, `FrontierSelection.LEAST_WORK`
compares estimates for reading both queues. The defaults count queued words.
The array readers count links to inspect, including links the rules will
reject. Pass both `start_work` and `target_work` in the same units. Choosing
the cheaper queue to read does not change how much a move costs.

## When can search stop?

The first meeting can be expensive. Suppose it costs seven moves and
a pending path has cost two. If there might be a completion costing
another three moves, we still have work to do.

`max_cost` is an **exclusive** limit on the combined cost. With `max_cost=7`,
a route costing seven is already too expensive. `max_lane_cost` applies
separately to each side. Once we have an answer, we only need cheaper ones.
A path can still finish a meeting when there is too little room for even
one more step of cost `MIN_EDGE_COST`.

A score can guide ordering without proving anything about the final cost.
Two guarantees let the algorithm safely skip some work.

- `is_upper_bounded_by_current_cost` means the score is at most the cost
  spent so far. The lowest score in a queue is therefore a lower bound
  on what any queued path has already cost.
- `is_lower_bound_on_total_cost` means the score is at most the cheapest
  cost of completing that path to the opposite endpoint under this
  reader's rules. To use it for meetings, this reader must be able to
  retrace every step from the other side, or that side must stay still.
  In Collide, both paths can reach pet even if pet has no outgoing links.
  Reaching cat from pet might be impossible, yet the meeting is valid.

When both readers can exactly reverse one another, any better route still
to be discovered must bridge the two sides. We checked every shared word
as soon as we found it. We can therefore add both pending path cost bounds
and the minimum cost of a connecting step. In Collide a new path can meet
a word the other side finished exploring long ago. We use the smaller of
the two pending cost bounds there.

These arguments require keeping every part of a potentially better route.
A finite queue or a per-side cap below the combined cap disables this
shortcut. When several estimates each bound the **whole** route, use the
strongest one. Adding them would count parts of the same route twice.
See `_remaining_cost_bound` in [algorithm.py](algorithm.py).
