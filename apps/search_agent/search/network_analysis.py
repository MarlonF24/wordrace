"""Read and measure dictionary graph snapshots without querying PostgreSQL.

Structural measurements use a simple directed graph: parallel relations count
as one possible move and self-links are removed. Undirected projections are
explicitly constructed for clustering and community experiments only.
"""

import random
from pathlib import Path
from typing import NamedTuple

import igraph as ig
import numpy as np
import polars as pl
from pydantic import BaseModel, PositiveInt

from search_agent.db import SelectableLexicalKey
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.igraph_search import (
    GRAPH_DATA_DIR,
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
)


class AnalysisSettings(BaseModel, extra="forbid", frozen=True):
    """Bound the exploratory work performed by the network analysis notebook.

    Pair samples are uniform among vertices incident to an allowed edge. They
    exclude isolated exported vertices and do not represent human-chosen words.
    Community and null-model work uses a bounded BFS-induced neighborhood,
    which is deliberately local and is not an unbiased graph sample.
    """

    graph_dir: Path = GRAPH_DATA_DIR
    seed: int = 42
    sampled_pairs: PositiveInt = 8
    neighborhood_vertices: PositiveInt = 1000
    null_replicates: PositiveInt = 5


class RouteSample(NamedTuple):
    """Aligned normal distances and minimum combined collide distances.

    Infinity means unreachable under that profile. Identical endpoints are
    excluded. Collide sums the moves from both roots to a common descendant.
    """

    normal: np.ndarray
    collide: np.ndarray


def load_network(
    constraints: EdgeConstraints, graph_dir: Path = GRAPH_DATA_DIR
) -> ig.Graph:
    """Load deduplicated allowed moves and retain every exported vertex.

    Node ids must be contiguous and zero-based, as produced by graph.py. Missing
    files or required columns raise rather than producing an empty network.
    Filtering precedes collection to avoid constructing the full multigraph.
    """
    nodes = pl.read_parquet(graph_dir / GRAPH_NODES_FILENAME).sort("node_id")
    if not np.array_equal(nodes["node_id"].to_numpy(), np.arange(len(nodes))):
        raise ValueError("Node ids must be contiguous and start at zero.")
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
        .collect()
    )
    graph = ig.Graph(n=len(nodes), edges=edges.to_numpy(), directed=True)
    graph.vs["name"] = nodes["word"].to_list()
    return graph


def network_summary(graph: ig.Graph) -> dict[str, int | float]:
    """Describe directed connectivity over all exported and active vertices.

    Largest-component fractions use all exported vertices as the denominator.
    Degree correlation follows directed out-degree to in-degree conventions.
    Undefined correlations remain NaN. A weak component ignores edge direction;
    a strong component permits directed travel between every pair of its nodes.
    """
    degrees_in = np.asarray(graph.degree(mode="in"))
    degrees_out = np.asarray(graph.degree(mode="out"))
    strong = graph.connected_components(mode="strong").sizes()
    weak = graph.connected_components(mode="weak").sizes()
    count = graph.vcount()
    return {
        "vertices": count,
        "active_vertices": int(np.count_nonzero(degrees_in + degrees_out)),
        "moves": graph.ecount(),
        "isolated_vertices": int(np.count_nonzero(degrees_in + degrees_out == 0)),
        "sinks": int(np.count_nonzero((degrees_out == 0) & (degrees_in > 0))),
        "sources": int(np.count_nonzero((degrees_in == 0) & (degrees_out > 0))),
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


def sample_routes(graph: ig.Graph, pairs: int, seed: int) -> RouteSample:
    """Measure exact normal and collide distances for seeded random endpoint pairs.

    Collide searches outgoing edges from both roots; it is not a reversed
    start-to-target route. Work is one pair at a time to bound distance-matrix
    memory. Pairwise BFS remains expensive on large networks.
    """
    rng = np.random.default_rng(seed)
    active = np.flatnonzero(np.asarray(graph.degree()) > 0)
    if len(active) < 2:
        raise ValueError("Route sampling requires two active vertices.")
    normal, collide = [], []
    for _ in range(pairs):
        start, target = rng.choice(active, size=2, replace=False).tolist()
        distances = np.asarray(graph.distances(source=[start, target], mode="out"))
        normal.append(distances[0, target])
        collide.append((distances[0] + distances[1]).min())
    return RouteSample(np.asarray(normal), np.asarray(collide))


def local_neighborhood(graph: ig.Graph, root: int, vertex_limit: int) -> ig.Graph:
    """Return a bounded induced weak BFS neighborhood with at least one vertex.

    Weak traversal treats links as undirected only for choosing the sample.
    Returned edges retain their original directions. Vertices keep word names.
    """
    if vertex_limit < 1:
        raise ValueError("vertex_limit must be positive.")
    vertices = []
    for vertex in graph.bfsiter(root, mode="all"):
        vertices.append(vertex.index)
        if len(vertices) == vertex_limit:
            break
    return graph.induced_subgraph(vertices)


def clustering_null_models(graph: ig.Graph, replicates: int, seed: int) -> pl.DataFrame:
    """Compare local undirected transitivity with two simple-graph null models.

    G(n,m) preserves vertex/edge counts. Edge-swap randomization also preserves
    the undirected degree sequence, with ten attempted swaps per edge. Finite
    swaps do not guarantee independent or fully mixed samples. These diagnostics
    concern only the supplied neighborhood, not the complete word network.
    """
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
