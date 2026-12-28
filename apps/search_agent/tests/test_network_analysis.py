"""Verify graph filtering and game-distance interpretation on a small snapshot."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import igraph as ig
import numpy as np
import polars as pl

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.igraph_search.search import (
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
)
from search_agent.search.network_analysis.analysis import (
    load_network,
    network_summary,
    sample_endpoint_pairs,
    sample_routes,
    summarize_core_reachability,
)


def test_analysis_filters_before_deduplicating_and_keeps_isolates(
    tmp_path: Path,
) -> None:
    """Parallel lexical links collapse only after POS and field selection."""
    pl.DataFrame(
        {"node_id": range(4), "word": ["a", "b", "c", "isolated"]}
    ).write_parquet(tmp_path / GRAPH_NODES_FILENAME)
    fields = list(SelectableLexicalKey)
    pl.DataFrame(
        {
            "source_id": [0, 0, 0, 1, 1, 2],
            "target_id": [1, 1, 0, 2, 0, 0],
            "edge_type": [fields.index(SelectableLexicalKey.GLOSSES)] * 5
            + [fields.index(SelectableLexicalKey.SYNONYMS)],
            "lemmatized": [1, 1, 1, 1, 0, 1],
            "target_pos": ["NOUN", "VERB", "NOUN", "NOUN", "NOUN", "NOUN"],
        }
    ).write_parquet(tmp_path / GRAPH_EDGES_FILENAME)
    graph = load_network(
        EdgeConstraints(
            available_lexical_fields=frozenset({SelectableLexicalKey.GLOSSES}),
            available_pos=frozenset({WinkPosTag.NOUN}),
        ),
        tmp_path,
    )
    assert graph.vcount() == 4
    assert set(graph.get_edgelist()) == {(0, 1), (1, 2)}
    summary = network_summary(graph)
    assert summary["isolated_vertices"] == 1
    assert summary["sinks"] == 1 and summary["sources"] == 1


def test_collide_sampling_follows_two_outgoing_lanes() -> None:
    """Distinct sources can meet even when neither can reach the other."""
    graph = ig.Graph(n=3, edges=[(0, 2), (1, 2)], directed=True)
    sample = sample_routes(graph, sample_endpoint_pairs(graph, pairs=20, seed=42))
    assert np.isinf(sample.normal).any()
    assert np.isfinite(sample.collide).all()
    assert set(sample.collide) <= {1, 2}


def test_import_from_notebook_directory_uses_installed_igraph() -> None:
    """The notebook directory must not shadow the installed graph library."""
    application = Path(__file__).resolve().parents[1]
    environment = os.environ | {"PYTHONPATH": str(application.parent)}
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import igraph\n"
                "from search_agent.search.network_analysis.analysis import load_network\n"
                "assert callable(igraph.Graph)"
            ),
        ],
        cwd=application / "search",
        env=environment,
        check=True,
        capture_output=True,
    )


def test_shared_pairs_remain_fixed_when_profile_loses_edges() -> None:
    """Stricter rules change distances rather than replacing sampled endpoints."""
    reference = ig.Graph(n=3, edges=[(0, 1), (1, 2), (2, 0)], directed=True)
    pairs = sample_endpoint_pairs(reference, pairs=10, seed=7, pool="eligible")
    assert np.array_equal(
        pairs, sample_endpoint_pairs(reference, pairs=10, seed=7, pool="eligible")
    )
    constrained = ig.Graph(n=3, edges=[(0, 1)], directed=True)
    result = sample_routes(constrained, pairs)
    assert len(result.normal) == len(pairs)
    assert np.isinf(result.normal).any()


def test_core_roles_separate_direction_from_weak_connectivity() -> None:
    """A tendril is neither IN nor OUT despite sharing the core's weak component."""
    # Nodes 0 and 1 are the core; 2 enters it, 3 leaves it, and 4 is a tendril.
    graph = ig.Graph(n=6, edges=[(0, 1), (1, 0), (2, 0), (1, 3), (2, 4)], directed=True)
    result = summarize_core_reachability(graph)
    assert result["vertices"].to_list() == [2, 1, 1, 2]
    assert result["fraction"].sum() == 1.0
