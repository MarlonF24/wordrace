# Search methods relevant to WordRace

This focused review connects published methods to the current experiments. It is
not an exhaustive survey or evidence that one method is best for WordRace.
Published speedups on other graphs must be measured again on our graph and CPU.

## The problem we need to solve

WordRace asks for a directed path through a dictionary graph. Game settings choose
which links are legal. Search must return the actual sequence of words, handle
unreachable destinations, and fit alongside other services on a server with about
6 GB of total memory. Directed start-to-target search and the collide meeting
objective require separate evaluation. The present experiments cover the former.

Relevant research includes learned search heuristics, distance indexes for large
networks, and shortest paths restricted to selected edge types. A search method
that performs well on road maps need not perform well on dictionary links. A
method that estimates distance accurately need not make efficient search decisions.

## Approaches and their applicability

| Work | Main mechanism | What it suggests for WordRace | Important limit |
| --- | --- | --- | --- |
| [Goldberg and Harrelson, Computing the Shortest Path: A* Search Meets Graph Theory](https://www.microsoft.com/en-us/research/publication/computing-the-shortest-path-a-search-meets-graph-theory/) | Store distances to and from landmarks, then use triangle inequalities as lower bounds during directed A*. | This is the foundation of our ALT control. Reference coverage and bidirectional search deserve explicit comparisons. | Their strong road-network results do not establish effectiveness on our graph. More references cost memory. |
| [Pándy et al., Learning Graph Search Heuristics, 2022](https://proceedings.mlr.press/v198/pandy22a/pandy22a.pdf) | PHIL collects search trajectories and exact distance labels, then learns a heuristic using graph representations and memory of explored nodes. | Training examples from actual search can address mistakes that random word pairs miss. We can first test this data-generation idea with existing models. | The full architecture uses a GNN and search-dependent memory. It is a larger change than collecting better examples. Their principal formulation uses greedy best-first search. |
| [Garrett et al., Learning to Rank for Synthesizing Planning Heuristics, 2016](https://ijcai.org/proceedings/2016/438) | Learn the ordering of states in a planning problem instead of minimizing distance error alone. | Compare decisions among states that actually compete during a search. | Our search combines distance already traveled with estimated remaining distance. Arbitrary transformations preserving the order of the heuristic alone can change that combined priority. Our existing sibling-ranking trials did not establish a benefit. |
| [Zaheer et al., Deep Sets, 2017](https://papers.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html) | Encode elements with shared weights and combine them so their ordering does not affect the result. | Treat each reference word's measurements as one element. This motivates the independent-reference pooling control. | It provides a design principle, rather than evidence of better pathfinding. Our mean/max pooling variant is not a reproduction of every architecture in the paper. |
| [Lee et al., Set Transformer, 2019](https://proceedings.mlr.press/v97/lee19d.html) | Use attention to model interactions among elements of a set. | Reference attention can combine evidence across references while remaining independent of reference order. | Our one-layer attention plus mean/max pooling is a related design, not a full reproduction. Attention overhead must be measured on the production CPU. |
| [Wang and Isola, On the Learning and Learnability of Quasimetrics, 2022](https://arxiv.org/abs/2206.15478) | Learn distance representations that permit asymmetry and obey the triangle inequality. | Directed distance has useful mathematical structure that our unconstrained regression heads do not enforce. | Structural guarantees do not automatically make predictions lower bounds on true graph distances. Unreachable pairs and multiple rule profiles need explicit treatment. |
| [Wang and Isola, Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings, 2022](https://arxiv.org/abs/2211.15120) | IQE provides another parameterization of asymmetric distances, with approximation and efficiency experiments. | A structured distance head is a concrete alternative to simply enlarging an MLP or transformer. | Its graph experiments do not establish performance on our full dictionary, arbitrary game rules, or bounded searches. It remains an untested candidate here. |
| [Akiba et al., Pruned Landmark Labeling, 2013](https://arxiv.org/pdf/1304.4661) | Precompute pruned distance labels so two vertices' labels answer an exact distance query. | Exact indexing is a serious alternative for a fixed rule profile. Section 6 covers directed graphs and path reconstruction. | Main performance experiments treat graphs as undirected. Directed labels, path information, construction memory and multiple profiles require separate measurements. |
| [Cauvi et al., Landmark Hub Labeling, 2024](https://drops.dagstuhl.de/entities/document/10.4230/OASIcs.ATMOS.2024.1) | Improve the space/query-time tradeoff of exact hub-based distance labels. | There are alternatives between storing every pairwise distance and repeatedly traversing the whole graph. | Reduced labels on benchmark graphs do not establish that the index fits our shared server. |
| [Hassan et al., Graph Indexing for Shortest-Path Finding over Dynamic Sub-Graphs, 2016](https://www.cs.purdue.edu/homes/aref/papers/sigmod2016.pdf) | Partition by edge labels and reuse indexed subpaths when answering queries allowing selected labels. | This directly addresses the difficulty of game settings changing the legal graph. | Its implementation relies on bounded reuse of subpaths. Cross-query caching is outside our current priority. Transfer to our particular lexical/POS rules needs validation. |
| [Cohen et al., FastMap for Shortest Path Computations, 2018](https://www.ijcai.org/Proceedings/2018/198) | Build a geometric embedding that supplies admissible search heuristics. | It illustrates that graph geometry can supply useful distance information without sentence embeddings. | The stated method applies to undirected graphs. Applying a symmetric distance directly would discard direction. |

## Implications for the next experiments

The strongest immediate data experiment is to retain states that the current
search actually encounters. For each training target, reverse BFS already gives
the exact remaining distance of every word. Collecting additional competing
states therefore does not require a separate exact search from every neighbour.
Compare a matched amount of this data against the existing sampling scheme.
Keep validation and test targets excluded from training-data collection.

If testing a ranking objective again, compare candidates from the actual search
frontier as well as siblings. Candidates from different search depths compete
using the distance already traveled plus the estimate of distance remaining.
Simple pairwise ranking among siblings describes only part of that decision.
The planning literature motivates this distinction but does not prove that a new
ranking loss will improve our current models.

The queued reference-pooling and reference-attention models test a specific
representation hypothesis on unchanged inputs. Their shared per-reference encoder
receives the source and target measurements together before combining references.
They use no learned reference IDs. The control separates the benefit of that
grouping from the additional benefit or cost of attention. Validation results
must precede any claim that this architecture improves search.

Quasimetric heads are a promising next architecture comparison. To test them
fairly, preserve the current graph inputs, split and training budget. Explain
which mathematical constraints are enforced by the representation, and evaluate
whether enforcing them improves actual routes. A finite learned head requires
separate handling of unreachable destinations. A proof about a model family is
not a proof of admissibility on our graph.

For deployment, exact indexing should remain a benchmark rather than assuming a
learned model is essential. Measure directed index size and construction peak
memory for the default profile first. Include the information needed to reconstruct
paths. A graph restricted by game rules needs a matching index or an algorithm
designed for those restrictions. Distances on a graph with extra edges can still
provide lower bounds, while its paths can violate the requested game rules.

## How to decide between candidates

Retain the tree as a serious candidate. In the completed fixed-candidate test it
has slightly lower mean distance error than the selected attention model. The
attention model solves more pooled reachable queries within 500 expansions, but
the paired target-bootstrap interval for that difference includes zero. Neither
measurement supports dismissing the tree.

Compare reachable success, correct handling of unreachable cases, returned path
length, elapsed time and memory. Report results by rule profile, source population
and actual distance. Count failed searches in success-versus-time plots. Keep
confidence intervals for means distinct from ranges of individual predictions.
Treat rows sharing a target as related observations. Final production selection
also needs measurements on the ARM CPU and a serving design that fits alongside
the other services.

The immediate priority is to finish the queued comparisons and inspect their
search failures. Then test search-derived training data and a structured directed
distance head. An exact-index feasibility measurement is a separate engineering
comparison. This review does not justify launching every architecture at once.
