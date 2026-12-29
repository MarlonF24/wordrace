"""Check that search follows the right words and rules after a graph export."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import polars as pl
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.generalised_search.link_lookup.array_lookup import ArrayGraph
from search_agent.search.generalised_search.link_lookup.database_lookup import (
    DatabaseLinkLookup,
)
from search_agent.search.graph.adjacency import allowed_tags, prepare_tagged_edges
from search_agent.search.graph.artifacts import GraphIdentity
from search_agent.search.graph.export import (
    compact_command,
    graph_edge_query,
    graph_node_query,
)


def graph_fixture(directory: Path) -> tuple[Path, GraphIdentity]:
    """Write two identical definition links, one synonym link and a word with no links."""
    directory.mkdir()
    pl.DataFrame({"node_id": [0, 1, 2], "word": ["a", "b", "isolated"]}).write_parquet(
        directory / "nodes.parquet"
    )
    fields = list(SelectableLexicalKey)
    pl.DataFrame(
        {
            "source_id": [0, 0, 0],
            "target_id": [1, 1, 1],
            "edge_type": [
                fields.index(SelectableLexicalKey.GLOSSES),
                fields.index(SelectableLexicalKey.GLOSSES),
                fields.index(SelectableLexicalKey.SYNONYMS),
            ],
            "lemmatized": [1, 1, 1],
            "target_pos": ["NOUN", "NOUN", "VERB"],
        }
    ).write_parquet(directory / "edges.parquet")
    identity = GraphIdentity.from_files(
        directory / "nodes.parquet", directory / "edges.parquet"
    )
    identity.write(directory)
    prepare_tagged_edges(directory / "edges.parquet", directory / "tagged", identity)
    return directory, identity


def test_arrays_follow_all_directions_without_combining_relation_labels(
    tmp_path: Path,
) -> None:
    """Find a → b in either direction without combining rules from separate occurrences."""
    directory, _ = graph_fixture(tmp_path / "graph")
    graph = ArrayGraph.load(directory / "nodes.parquet", directory / "tagged")
    rules = EdgeConstraints(
        available_lexical_fields=frozenset({SelectableLexicalKey.GLOSSES}),
        available_pos=frozenset({WinkPosTag.NOUN}),
    )

    async def check() -> None:
        """The noun in the definition allows a move even when we look up its source."""
        outgoing = await graph.outgoing.bind_constraints(rules)(["a", "b", "isolated"])
        incoming = await graph.incoming.bind_constraints(rules)(["a", "b"])
        union = await graph.bidirectional.bind_constraints(rules)(["a", "b"])
        assert [edge.target for edge in outgoing["a"]] == ["b"]
        assert not outgoing["b"] and not outgoing["isolated"]
        assert [edge.target for edge in incoming["b"]] == ["a"]
        assert [edge.target for edge in union["a"]] == ["b"]
        assert [edge.target for edge in union["b"]] == ["a"]

        # The verb occurs only in synonyms. Allowing verbs in definitions gives no moves.
        mismatched = rules.model_copy(
            update={"available_pos": frozenset({WinkPosTag.VERB})}
        )
        assert not (await graph.outgoing.bind_constraints(mismatched)(["a"]))["a"]

    asyncio.run(check())


def test_compact_export_preserves_word_ids_and_counts_distinct_moves(
    tmp_path: Path,
) -> None:
    """Load a fresh build and count one move even when several occurrences qualify."""
    # Prepare a separate copy just as an operator would before switching graphs.
    source, identity = graph_fixture(tmp_path / "source")
    destination = tmp_path / "compact"
    compact_command(source, destination)
    graph = ArrayGraph.load_compact(destination)
    assert graph.identity == identity

    # Ask for a repeated word, a missing word and an isolated word in the same batch.
    adjacency = graph.outgoing.adjacencies[0]
    counts = adjacency.degree(np.array([0, -1, 0, 2]), allowed_tags(EdgeConstraints()))
    assert counts.tolist() == [1, 0, 1, 0]

    # Rebuilding in place could mix word IDs and links while the API reads them.
    with pytest.raises(ValueError, match="new or empty"):
        compact_command(source, destination)


def test_equal_sized_different_node_mapping_is_rejected(tmp_path: Path) -> None:
    """Reject links after two words exchange IDs, even if the word count stays the same."""
    directory, _ = graph_fixture(tmp_path / "graph")
    pl.DataFrame({"node_id": [0, 1, 2], "word": ["b", "a", "isolated"]}).write_parquet(
        directory / "nodes.parquet"
    )
    with pytest.raises(ValueError, match="identity"):
        ArrayGraph.load(directory / "nodes.parquet", directory / "tagged")


def test_export_selects_vocabulary_without_embedding_dependency() -> None:
    """Node and edge exports share the filtered Words query, including isolated vertices."""
    nodes = str(graph_node_query().compile(compile_kwargs={"literal_binds": True}))
    edges = graph_edge_query()
    assert "dictionary.words" in nodes and "ml.embeddings" not in nodes + edges
    assert "!~" in nodes and "word != ''" in nodes
    assert nodes in edges and "AS d" in edges


def test_database_lowercases_tokens_without_enforcing_snapshot_membership() -> None:
    """Keep one copy of each spelling, including words absent from the saved graph."""
    session = AsyncMock(spec=AsyncSession)
    result = MagicMock()
    result.__iter__.return_value = [
        ("source", {"word": {"glosses": {"NOUN": ["Having", "having", "unlisted"]}}})
    ]
    session.execute.return_value = result

    async def check() -> None:
        """Verify live lookup normalization without adding vocabulary reads."""
        reader = DatabaseLinkLookup(session).bind_constraints(
            EdgeConstraints(lemmatized=False)
        )
        links = await reader(["source"])
        assert [edge.target for edge in links["source"]] == ["having", "unlisted"]
        assert session.execute.await_count == 1

    asyncio.run(check())


def test_igraph_reads_the_same_embedding_independent_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exact backend checks snapshot identity and preserves isolated vertices."""
    from search_agent.search.igraph_search import search as module

    directory, _ = graph_fixture(tmp_path / "exact")
    monkeypatch.setattr(module, "GRAPH_DATA_DIR", directory)
    search_type = module.IgraphSearch
    for cache in (
        search_type._graphs,
        search_type._filtered_graphs,
        search_type._word_to_id,
        search_type._id_to_word,
    ):
        cache.clear()
    search_type._artifacts_validated = False

    async def check() -> None:
        """Resolve exact routes through the shared identified graph snapshot."""
        search = search_type()
        found = await search.search_regular("A", "B")
        assert found is not None and found.start_path == ("a", "b")
        assert await search.search_regular("a", "isolated") is None

    try:
        asyncio.run(check())
    finally:
        for cache in (
            search_type._graphs,
            search_type._filtered_graphs,
            search_type._word_to_id,
            search_type._id_to_word,
        ):
            cache.clear()
        search_type._artifacts_validated = False
