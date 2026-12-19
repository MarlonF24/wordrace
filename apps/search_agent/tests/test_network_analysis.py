"""Verify graph filtering and game-distance interpretation on a small snapshot."""

from pathlib import Path

import igraph as ig
import numpy as np
import polars as pl

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.igraph_search import GRAPH_EDGES_FILENAME, GRAPH_NODES_FILENAME
from search_agent.search.network_analysis import (
    load_network,
    network_summary,
    sample_routes,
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
    sample = sample_routes(graph, pairs=20, seed=42)
    assert np.isinf(sample.normal).any()
    assert np.isfinite(sample.collide).all()
    assert set(sample.collide) <= {1, 2}
