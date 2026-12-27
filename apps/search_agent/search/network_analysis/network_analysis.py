"""Read and measure dictionary graph snapshots without querying PostgreSQL.

Structural measurements use a simple directed graph: parallel relations count
as one possible move and self-links are removed. Undirected projections are
explicitly constructed for clustering and community experiments only.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import NamedTuple

import igraph as ig
import numpy as np
import polars as pl
from pydantic import BaseModel, PositiveInt
from search_agent.db import SelectableLexicalKey
from search_agent.search.contracts import EdgeConstraints, EdgeDirection
from search_agent.search.graph.artifacts import (
    GRAPH_DATA_DIR,
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
)


class AnalysisSettings(BaseModel, extra="forbid", frozen=True):
    """Limit the work requested by the network-analysis notebook.

    A profile is one EdgeConstraints configuration. Reusing the same endpoint IDs
    across profiles measures how their allowed moves differ without changing words.
    Sampled endpoints are not intended to represent choices made by human players.

    Attributes:
        graph_dir: Directory containing the node and edge Parquets for one snapshot.
        seed: Seed for reproducible endpoint/neighborhood comparison choices.
        sampled_pairs: Positive number of distinct-endpoint pairs to sample. A pair
            is ordered; individual words can reappear in different pairs.
        neighborhood_vertices: Maximum vertices retained around a chosen root for
            expensive local analyses. This is a local BFS sample, not a random graph
            sample or a maximum route length.
        null_replicates: Number of randomized reference graphs for each null-model
            family. More replicates improve comparisons but require more work.
    """

    graph_dir: Path = GRAPH_DATA_DIR
    seed: int = 42
    sampled_pairs: PositiveInt = 16
    neighborhood_vertices: PositiveInt = 1000
    null_replicates: PositiveInt = 5


class RouteSample(NamedTuple):
    """Keep exact route lengths aligned with a supplied sequence of endpoint pairs.

    Attributes:
        normal: Directed moves from each pair's start to its target, in pair order.
        collide: Smallest combined move count from both roots to a common descendant,
            in that same order. Both lanes follow outgoing links.

    Infinity means no route under the selected profile. These are move counts, not
    path arrays; paths include an extra initial word per lane.
    """

    normal: np.ndarray
    collide: np.ndarray


def load_network(
    constraints: EdgeConstraints,
    graph_dir: Path = GRAPH_DATA_DIR,
    *,
    direction: EdgeDirection = EdgeDirection.OUTGOING,
) -> ig.Graph:
    """Read the allowed moves while preserving every exported word's vertex ID.

    Args:
        constraints: Displayed/base-form mode and allowed dictionary fields/token POS.
            See EdgeConstraints; filtering occurs before repeated relations collapse.
        graph_dir: Directory containing GRAPH_NODES_FILENAME and GRAPH_EDGES_FILENAME.

    Returns:
        A directed igraph graph with repeated source/target relations collapsed and
        self-links removed. The name vertex attribute contains each dictionary word.
        Words isolated by filtering remain present with their original vertex IDs.

    Raises:
        ValueError: Node IDs are not contiguous and zero-based. Missing files/columns
            raise their normal read/schema errors instead of yielding an empty graph.
    """
    # Keep the exported vertex order so pairs remain comparable across rule profiles.
    nodes = pl.read_parquet(graph_dir / GRAPH_NODES_FILENAME).sort("node_id")
    # Reject ID gaps before treating table positions as graph vertex IDs.
    if not np.array_equal(nodes["node_id"].to_numpy(), np.arange(len(nodes))):
        raise ValueError("Node ids must be contiguous and start at zero.")
    # Translate selected section names to the numeric edge IDs used in the export.
    field_ids = [
        index
        for index, field in enumerate(SelectableLexicalKey)
        if field in constraints.available_lexical_fields
    ]
    # Collapse repeated relations only after applying all game constraints.
    edges = (
        pl.scan_parquet(graph_dir / GRAPH_EDGES_FILENAME)
        .filter(
            (pl.col("lemmatized") == int(constraints.lemmatized))
            & pl.col("edge_type").is_in(field_ids)
            & pl.col("target_pos").is_in(
                [pos.value for pos in constraints.available_pos]
            )
            & (pl.col("source_id") != pl.col("target_id"))
        )
        .select("source_id", "target_id")
        .unique()
        .sort("source_id", "target_id")
        .collect()
    )
    # Construct the filtered graph with all exported words, including isolated vertices.
    graph = ig.Graph(n=len(nodes), edges=edges.to_numpy(), directed=True)
    graph.vs["name"] = nodes["word"].to_list()
    # Projection affects this traversal graph while stored background measurements remain directed.
    if direction is EdgeDirection.INCOMING:
        graph.reverse_edges()
    elif direction is EdgeDirection.BIDIRECTIONAL:
        graph = graph.as_undirected(mode="collapse").as_directed(mode="mutual")
    return graph


def network_summary(graph: ig.Graph) -> dict[str, int | float]:
    """Measure size, degree, and connectivity of the supplied directed graph.

    Args:
        graph: Graph whose vertices/edges should be counted, normally from load_network.

    Returns:
        Named statistics: vertices counts all words; active_vertices excludes isolated
        words; moves counts directed edges; density is the fraction of possible
        non-self directed edges. zero_in_degree/zero_out_degree include isolated
        vertices, while sources/sinks require at least one edge in the other direction.

        strong_components require directed travel between every pair of members;
        weak_components ignore direction. largest_*_vertices/fraction describe the
        largest of each, using all exported vertices as the fraction denominator.
        mean_in_degree, max_in_degree, and max_out_degree describe link counts.
        reciprocity measures reverse-edge pairing; directed_degree_assortativity
        correlates source out-degree with destination in-degree. Undefined values
        remain NaN rather than being interpreted as absence of a relationship.
    """
    # Count incoming/outgoing moves before classifying sinks, sources, and isolates.
    degrees_in = np.asarray(graph.degree(mode="in"))
    degrees_out = np.asarray(graph.degree(mode="out"))
    strong = graph.connected_components(mode="strong").sizes()
    weak = graph.connected_components(mode="weak").sizes()
    count = graph.vcount()
    return {
        "vertices": count,
        "active_vertices": int(np.count_nonzero(degrees_in + degrees_out)),
        "moves": graph.ecount(),
        "density": graph.density(loops=False) if count > 1 else 0.0,
        "zero_in_degree": int(np.count_nonzero(degrees_in == 0)),
        "zero_out_degree": int(np.count_nonzero(degrees_out == 0)),
        "isolated_vertices": int(np.count_nonzero(degrees_in + degrees_out == 0)),
        "sinks": int(np.count_nonzero((degrees_out == 0) & (degrees_in > 0))),
        "sources": int(np.count_nonzero((degrees_in == 0) & (degrees_out > 0))),
        "largest_strong_vertices": max(strong, default=0),
        "largest_weak_vertices": max(weak, default=0),
        "mean_in_degree": float(degrees_in.mean()) if count else 0.0,
        "max_in_degree": int(degrees_in.max(initial=0)),
        "max_out_degree": int(degrees_out.max(initial=0)),
        "strong_components": len(strong),
        "weak_components": len(weak),
        "largest_strong_fraction": max(strong, default=0) / count if count else 0.0,
        "largest_weak_fraction": max(weak, default=0) / count if count else 0.0,
        "reciprocity": graph.reciprocity(ignore_loops=True)
        if graph.ecount()
        else float("nan"),
        "directed_degree_assortativity": graph.assortativity_degree(directed=True)
        if graph.ecount()
        else float("nan"),
    }


def sample_endpoint_pairs(
    graph: ig.Graph, pairs: int, seed: int, pool: str = "all"
) -> np.ndarray:
    """Choose ordered endpoint IDs to reuse under several game-rule profiles.

    Args:
        graph: Reference graph defining vertex IDs and eligible endpoint pools.
        pairs: Positive number of pairs to draw. No pair contains the same ID twice;
            words and even complete pairs can repeat across separate draws.
        seed: NumPy seed for reproducible sampling from the reference pools.
        pool: "all" draws uniformly from every exported vertex. "eligible" requires
            starts to have outgoing links and targets to have incoming links in this
            reference profile; it does not guarantee a route between the two.

    Returns:
        Integer matrix (pairs, 2): start ID then target ID. Reuse these exact IDs on
        graphs from the same snapshot to compare rules without changing endpoints.

    Raises:
        ValueError: Count/pool is invalid or no distinct endpoint pair is possible.
    """
    # Require a usable sampling request before drawing any endpoint IDs.
    if pairs < 1 or pool not in {"all", "eligible"}:
        raise ValueError("Use a positive pair count and an all/eligible pool.")
    rng = np.random.default_rng(seed)
    # Uniform all-word sampling requires two different vertices within each pair.
    if pool == "all":
        if graph.vcount() < 2:
            raise ValueError("Route sampling requires two vertices.")
        return np.asarray(
            [rng.choice(graph.vcount(), size=2, replace=False) for _ in range(pairs)]
        )

    # Draw independently from fixed start/target pools, excluding equal roots.
    starts = np.flatnonzero(np.asarray(graph.degree(mode="out")) > 0)
    targets = np.flatnonzero(np.asarray(graph.degree(mode="in")) > 0)
    if not len(starts) or not len(targets):
        raise ValueError("The eligible endpoint pools must be nonempty.")
    if len(starts) == len(targets) == 1 and starts[0] == targets[0]:
        raise ValueError("The eligible pools contain no distinct endpoint pair.")
    # Redraw equal endpoints without changing the fixed eligible source/target pools.
    result = []
    for _ in range(pairs):
        start, target = int(rng.choice(starts)), int(rng.choice(targets))
        while start == target:
            start, target = int(rng.choice(starts)), int(rng.choice(targets))
        result.append((start, target))
    return np.asarray(result)


def sample_routes(graph: ig.Graph, endpoint_pairs: np.ndarray) -> RouteSample:
    """Measure regular and collide distances for each supplied ordered pair.

    Args:
        graph: Directed graph for one chosen profile; every edge is one move.
        endpoint_pairs: Integer matrix (pairs, 2) with distinct in-range IDs in each
            row. IDs must refer to the same words when reusing pairs across profiles.

    Returns:
        RouteSample with one regular and one combined collide distance per pair.
        Unreachable pairs retain infinity, including words isolated by stricter rules.
        Each pair is processed separately to bound temporary distance-matrix memory.

    Raises:
        ValueError: Pair shape, ID dtype, range, or distinctness is invalid.
    """
    # Validate pair dimensions and integer IDs before indexing distance arrays.
    if (
        endpoint_pairs.ndim != 2
        or endpoint_pairs.shape[1] != 2
        or not np.issubdtype(endpoint_pairs.dtype, np.integer)
    ):
        raise ValueError("Endpoint pairs must be an integer matrix with two columns.")
    # Exclude out-of-range and equal endpoints from this route-comparison sample.
    if (
        np.any(endpoint_pairs < 0)
        or np.any(endpoint_pairs >= graph.vcount())
        or np.any(endpoint_pairs[:, 0] == endpoint_pairs[:, 1])
    ):
        raise ValueError("Endpoint pairs require distinct IDs within the snapshot.")
    # Measure both route modes for each exact pair, keeping unreachable distances
    # infinite.
    normal, collide = [], []
    for start, target in endpoint_pairs.tolist():
        distances = np.asarray(graph.distances(source=[start, target], mode="out"))
        normal.append(distances[0, target])
        collide.append((distances[0] + distances[1]).min())
    return RouteSample(np.asarray(normal), np.asarray(collide))


def core_roles(graph: ig.Graph) -> pl.DataFrame:
    """Count which words can reach, or be reached from, the largest strong component.

    Args:
        graph: Nonempty directed graph. A strong component is a set where every
            vertex can reach every other by following directed edges.

    Returns:
        Table with role, vertices, and fraction columns. Core is one largest strong
        component (first in library order if tied). IN reaches the core; OUT is
        reached from it; the final group lies in neither set. That group can include
        both weakly connected branches and entirely disconnected words.

    Raises:
        ValueError: The graph contains no vertices.
    """
    # There is no reference component to classify around in an empty graph.
    if not graph.vcount():
        raise ValueError("Core roles require a nonempty graph.")
    # Choose one largest mutually reachable region as the directed reference core.
    components = graph.connected_components(mode="strong")
    largest = components[int(np.argmax(components.sizes()))]
    root = largest[0]
    # Traverse toward and away from the core separately; direction determines each role.
    reaches_core = np.zeros(graph.vcount(), dtype=bool)
    reached_from_core = np.zeros(graph.vcount(), dtype=bool)
    reaches_core[graph.subcomponent(root, mode="in")] = True
    reached_from_core[graph.subcomponent(root, mode="out")] = True
    # Separate the core, one-way-connected regions, and the remaining vertices.
    counts = {
        "Core: largest strong component": len(largest),
        "IN: can reach the core": int(
            np.count_nonzero(reaches_core & ~reached_from_core)
        ),
        "OUT: reachable from the core": int(
            np.count_nonzero(reached_from_core & ~reaches_core)
        ),
        "Neither IN, OUT, nor core": int(
            np.count_nonzero(~reaches_core & ~reached_from_core)
        ),
    }
    return pl.DataFrame(
        [
            {"role": role, "vertices": count, "fraction": count / graph.vcount()}
            for role, count in counts.items()
        ]
    )


def local_neighborhood(graph: ig.Graph, root: int, vertex_limit: int) -> ig.Graph:
    """Select a bounded nearby region, retaining its original directed edges.

    Args:
        graph: Directed source graph whose vertices may carry word names.
        root: Vertex ID from which to begin breadth-first traversal.
        vertex_limit: Positive maximum number of selected vertices, including root.

    Returns:
        Induced subgraph on the selected vertices, meaning all original edges between
        them are included. Traversal ignores direction only when choosing vertices.
        Returned vertex IDs are local to the subgraph; word-name attributes survive.

    Raises:
        ValueError: vertex_limit is not positive; invalid root IDs are rejected by
            igraph.
    """
    # The sampled neighborhood must retain at least its root vertex.
    if vertex_limit < 1:
        raise ValueError("vertex_limit must be positive.")
    # Use breadth-first distance ignoring direction to select nearby words, then retain
    # their edges.
    vertices = []
    for vertex in graph.bfsiter(root, mode="all"):
        vertices.append(vertex.index)
        if len(vertices) == vertex_limit:
            break
    return graph.induced_subgraph(vertices)


def clustering_null_models(graph: ig.Graph, replicates: int, seed: int) -> pl.DataFrame:
    """Compare triangle clustering with randomized undirected reference graphs.

    Args:
        graph: Local directed graph to analyze; a simplified undirected copy is used.
        replicates: Number of randomized graphs produced for each reference family.
        seed: Seed installed as igraph's process-wide random generator. This also
            affects later igraph operations until another generator is installed.

    Returns:
        Table of model, replicate, and transitivity. The observed graph is included.
        G(n,m) keeps vertex/edge counts; edge swaps also preserve each vertex's degree.
        Ten attempted swaps per edge do not guarantee independent, fully mixed samples.
        These results describe the supplied region, not the entire dictionary graph.
    """
    # Compare triangle closure on a simplified undirected copy of this region.
    projection = graph.as_undirected(mode="collapse")
    projection.simplify()
    ig.set_random_number_generator(random.Random(seed))
    rows = [
        {
            "model": "observed",
            "replicate": 0,
            "transitivity": projection.transitivity_undirected(mode="zero"),
        }
    ]
    # Library graph generators provide count-matched and degree-matched references.
    for index in range(replicates):
        random_graph = ig.Graph.Erdos_Renyi(
            n=projection.vcount(), m=projection.ecount()
        )
        rewired = projection.copy()
        rewired.rewire(n=10 * projection.ecount(), mode="simple")
        rows.extend(
            [
                {
                    "model": "G(n,m)",
                    "replicate": index,
                    "transitivity": random_graph.transitivity_undirected(mode="zero"),
                },
                {
                    "model": "degree-preserving swaps",
                    "replicate": index,
                    "transitivity": rewired.transitivity_undirected(mode="zero"),
                },
            ]
        )
    return pl.DataFrame(rows)
