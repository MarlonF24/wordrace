"""Find exact fewest-move routes in an exported dictionary graph.

The node Parquet maps words to integer vertex IDs. Each row of the edge Parquet
records a source, a destination, its dictionary field, displayed/base-form mode,
and the clicked token's POS in source text. Filtering keeps vertex IDs stable.

Regular search follows directed links to the requested destination. Collide
search follows outgoing links from both roots and minimizes their combined
number of moves to a common word. No learned score or expansion budget is used.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import igraph as ig
import numpy as np
import polars as pl
from jaxtyping import Float
from pydantic import ConfigDict, validate_call
from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.environment import ENV
from search_agent.logger import logger
from search_agent.search.contracts import (
    DEFAULT_EDGE_CONSTRAINTS,
    CollideSearchResult,
    EdgeConstraints,
    LookupWord,
    RegularSearchResult,
)
from search_agent.search.graph.artifacts import (
    GRAPH_DATA_DIR,
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
    REQUIRED_EDGE_COLUMNS,
    REQUIRED_NODE_COLUMNS,
    GraphIdentity,
)

# Validate public word inputs once, preserving the already-typed game constraints.
CALL_VALIDATION = ConfigDict(strict=True)
"""Pydantic call-validation options for project objects and public search inputs."""


class IgraphSearch:
    """Reuse graph snapshots to find routes with the fewest legal moves.

    Graphs are loaded on first use and shared across instances. Each exported edge
    costs one move. Filtered copies retain all vertices even when rules remove their
    incident links; the bounded cache avoids rebuilding frequently used profiles.
    """

    _graphs: ClassVar[dict[bool, ig.Graph]] = {}
    """Complete graphs indexed by the boolean displayed/base-form setting."""
    _filtered_graphs: ClassVar[
        dict[
            tuple[
                bool,
                frozenset[SelectableLexicalKey],
                frozenset[WinkPosTag],
            ],
            ig.Graph,
        ]
    ] = {}
    """Graph copies keyed by mode, allowed dictionary fields, and
    allowed token POS. Dictionary insertion order tracks least-recent use;
    ENV.max_filtered_graph_cache_size limits these copies, not _graphs."""
    _word_to_id: ClassVar[dict[str, int]] = {}
    """Shared lowercase-word to vertex-ID mapping from the node file."""
    _id_to_word: ClassVar[dict[int, str]] = {}
    """Reverse mapping used to turn returned vertex paths into words."""
    _artifacts_validated: ClassVar[bool] = False
    """Whether the required edge columns and POS values have
    already been checked during this process's graph loading."""
    _lexical_field_to_id: ClassVar[dict[SelectableLexicalKey, int]] = {
        lexical_field: index for index, lexical_field in enumerate(SelectableLexicalKey)
    }
    """Enum-order mapping from SelectableLexicalKey to the
    small integer edge_type values written by search.graph.export.export_graph."""

    def _load_graph(self, lemmatized: bool) -> None:
        """Load the links for one word form and keep them for later searches.

        If the nodes or edges file is missing, log a warning and return without
        loading the graph. Keep the dictionary section and part of speech on
        each link so later searches can apply different rules.

        Args:
            lemmatized: When True, a link on "eats" leads to its lemma "eat".
                When False, the same link leads to "eats". Both graphs use
                the same IDs for the same words.

        Raises:
            ValueError: A required column is missing or a link has a missing
                or unknown part of speech.
        """
        # Locate both parts of the snapshot before attempting to reuse a partial graph.
        nodes_path = GRAPH_DATA_DIR / GRAPH_NODES_FILENAME
        edges_path = GRAPH_DATA_DIR / GRAPH_EDGES_FILENAME
        if not nodes_path.exists() or not edges_path.exists():
            logger.warning(
                "Graph data not found at %s; IgraphSearch is unavailable.",
                GRAPH_DATA_DIR,
            )
            return

        logger.info("Loading IgraphSearch graph with lemmatized=%s.", lemmatized)
        identity = GraphIdentity.read(GRAPH_DATA_DIR)
        nodes = identity.verify_nodes(nodes_path)
        identity.verify_edges(edges_path)
        edges = pl.read_parquet(edges_path)
        search_type = type(self)

        # Node IDs are shared by both edge modes and only need to be loaded once.
        if not search_type._word_to_id:
            self._validate_columns(nodes, REQUIRED_NODE_COLUMNS, nodes_path)
            search_type._word_to_id = dict(
                zip(nodes["word"], nodes["node_id"], strict=True)
            )
            search_type._id_to_word = dict(
                zip(nodes["node_id"], nodes["word"], strict=True)
            )

        # Check the shared artifact format before assigning its columns as edge
        # attributes.
        if not search_type._artifacts_validated:
            self._validate_columns(edges, REQUIRED_EDGE_COLUMNS, edges_path)
            self._validate_target_pos(edges, edges_path)
            search_type._artifacts_validated = True

        # Select the requested word-form mode while preserving relation/POS attributes.
        edges = edges.filter(pl.col("lemmatized") == (1 if lemmatized else 0))
        graph = ig.Graph(n=len(search_type._word_to_id), directed=True)
        graph.add_edges(edges.select(["source_id", "target_id"]).to_numpy())
        graph.es["edge_type"] = edges["edge_type"].to_numpy().astype(np.int16)
        graph.es["target_pos"] = edges["target_pos"].to_list()
        search_type._graphs[lemmatized] = graph
        logger.info(
            "Graph loaded with %d nodes and %d edges.", graph.vcount(), graph.ecount()
        )

    @staticmethod
    def _validate_columns(
        frame: pl.DataFrame,
        required_columns: frozenset[str],
        path: Path,
    ) -> None:
        """Reject an exported table missing fields required by exact search.

        Args:
            frame: Loaded node or edge table whose column names are inspected.
            required_columns: Names the selected artifact format must provide.
            path: Artifact path included in a ValueError to identify the invalid file.
        """
        missing_columns = required_columns.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                f"Graph artifact {path} is missing required columns: {sorted(missing_columns)}."
            )

    @staticmethod
    def _validate_target_pos(edges: pl.DataFrame, path: Path) -> None:
        """Check that edge POS values describe recognized Wink token tags.

        Args:
            edges: Loaded edge table with a target_pos column. That name refers to the
                clicked target token in the source text, not its dictionary entry's POS.
            path: Artifact path used in diagnostics for null or unknown values.

        Raises:
            ValueError: A target_pos value is null or outside the WinkPosTag enum.
        """
        target_pos = edges["target_pos"]
        if target_pos.null_count():
            raise ValueError(f"Graph artifact {path} contains null target_pos values.")

        unknown_pos = set(target_pos.unique()).difference(
            pos.value for pos in WinkPosTag
        )
        if unknown_pos:
            raise ValueError(
                f"Graph artifact {path} contains unknown target_pos values: {sorted(unknown_pos)}."
            )

    def _get_graph(self, edge_constraints: EdgeConstraints) -> ig.Graph | None:
        """Obtain the graph containing only moves allowed by the selected rules.

        Args:
            edge_constraints: Raw/lemma mode, enabled dictionary fields, and allowed
                clicked-token POS values. All-enabled settings reuse a complete graph.

        Returns:
            A cached or newly filtered graph, retaining original vertex IDs. None means
            graph files are unavailable or no fields/POS values are enabled. A
            restrictive
            rule set can also return a valid graph with vertices but no edges.
        """
        # Reuse process-level graphs; load this raw/lemma mode only if it is absent.
        search_type = type(self)
        if edge_constraints.lemmatized not in search_type._graphs:
            self._load_graph(edge_constraints.lemmatized)

        graph = search_type._graphs.get(edge_constraints.lemmatized)
        if graph is None:
            return None

        # Complete default sets select the base graph without allocating a
        # filtered copy or a redundant cache entry.
        if edge_constraints.available_lexical_fields == frozenset(
            SelectableLexicalKey
        ) and edge_constraints.available_pos == frozenset(WinkPosTag):
            return graph
        if (
            not edge_constraints.available_lexical_fields
            or not edge_constraints.available_pos
        ):
            return None

        cache_key = (
            edge_constraints.lemmatized,
            edge_constraints.available_lexical_fields,
            edge_constraints.available_pos,
        )
        # An exact rule-set match can reuse its graph without scanning all edges again.
        if cache_key in search_type._filtered_graphs:
            # Move this entry to the end so cache eviction removes the least recently
            # used graph.
            cached_graph = search_type._filtered_graphs.pop(cache_key)
            search_type._filtered_graphs[cache_key] = cached_graph
            return cached_graph

        # Evict the least recently used filtered copy before retaining a new one.
        if len(search_type._filtered_graphs) >= ENV.max_filtered_graph_cache_size:
            del search_type._filtered_graphs[next(iter(search_type._filtered_graphs))]

        # Select edges by both dictionary section and the clicked token's contextual
        # POS.
        allowed_edge_types = {
            self._lexical_field_to_id[lexical_field]
            for lexical_field in edge_constraints.available_lexical_fields
        }
        allowed_pos = {pos.value for pos in edge_constraints.available_pos}
        selected_edges = graph.es.select(edge_type_in=allowed_edge_types).select(
            target_pos_in=allowed_pos
        )

        logger.info(
            "Creating filtered graph with lemmatized=%s, lexical fields=%s, POS=%s.",
            edge_constraints.lemmatized,
            {field.value for field in edge_constraints.available_lexical_fields},
            allowed_pos,
        )
        # Preserve word IDs even when filtering removes every link for a word.
        filtered_graph = graph.subgraph_edges(
            selected_edges.indices,
            delete_vertices=False,
        )
        search_type._filtered_graphs[cache_key] = filtered_graph
        return filtered_graph

    @validate_call(config=CALL_VALIDATION)
    async def search_regular(
        self,
        start: LookupWord,
        target: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
    ) -> RegularSearchResult | None:
        """Return a route with the fewest moves from start to target.

        Args:
            start: Word from which to follow outgoing links, converted according
                to LookupWord.
            target: Word to reach, converted according to LookupWord.
            edge_constraints: Allowed link forms, dictionary fields, and parts of
                speech.

        Returns:
            A path including both endpoints, or None if either word or the graph
            is unavailable, or no allowed route exists. Identical endpoints
            return a one-word path without checking the graph.

        Raises:
            pydantic.ValidationError: An endpoint violates LookupWord constraints.
        """
        # Equal normalized endpoints need no graph loading.
        if start == target:
            return RegularSearchResult(start_path=(start,))

        graph = self._get_graph(edge_constraints)
        start_id = self._word_to_id.get(start)
        target_id = self._word_to_id.get(target)
        if graph is None or start_id is None or target_id is None:
            return None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            paths = graph.get_shortest_paths(
                start_id,
                to=target_id,
                mode="out",
                output="vpath",
            )
        if not paths or not paths[0]:
            return None

        return RegularSearchResult(
            start_path=tuple(self._id_to_word[word_id] for word_id in paths[0])
        )

    @validate_call(config=CALL_VALIDATION)
    async def search_collide(
        self,
        start: LookupWord,
        target: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
    ) -> CollideSearchResult | None:
        """Find meeting paths with the fewest moves across both sides combined.

        Args:
            start: Initial word for the first side, converted according to LookupWord.
            target: Initial word for the second side, converted according to LookupWord.
            edge_constraints: Allowed links, applied equally to both sides.

        Returns:
            Two paths including their initial and meeting words, or None if a
            word or graph is unavailable, or no common word is reachable.
            Identical endpoints return two one-word paths without checking the graph.

        Raises:
            pydantic.ValidationError: An endpoint violates LookupWord constraints.
        """
        # Equal normalized endpoints already meet without loading the graph.
        if start == target:
            return CollideSearchResult(start_path=(start,), target_path=(target,))

        graph = self._get_graph(edge_constraints)
        start_id = self._word_to_id.get(start)
        target_id = self._word_to_id.get(target)
        if graph is None or start_id is None or target_id is None:
            return None

        # Both sides follow outgoing links. Calculate the moves from each
        # endpoint to every word so we can choose the smallest combined count.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            distances = np.asarray(
                graph.distances(source=[start_id, target_id], mode="out"),
                dtype=np.float32,
            )

        # An infinite distance means one side cannot reach that word; exclude it.
        combined_distances = distances[0] + distances[1]
        reachable_vertices = np.flatnonzero(np.isfinite(combined_distances))
        if reachable_vertices.size == 0:
            return None

        meeting_id = int(
            reachable_vertices[np.argmin(combined_distances[reachable_vertices])]
        )
        start_path_ids = graph.get_shortest_paths(
            start_id,
            to=meeting_id,
            mode="out",
            output="vpath",
        )[0]
        target_path_ids = graph.get_shortest_paths(
            target_id,
            to=meeting_id,
            mode="out",
            output="vpath",
        )[0]
        return CollideSearchResult(
            start_path=tuple(self._id_to_word[word_id] for word_id in start_path_ids),
            target_path=tuple(self._id_to_word[word_id] for word_id in target_path_ids),
        )

    @validate_call(config=CALL_VALIDATION)
    def out_neighbors(
        self,
        word: LookupWord,
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
    ) -> tuple[str, ...]:
        """List the words reached by one outgoing move from a dictionary key.

        Args:
            word: Source word, converted according to LookupWord.
            edge_constraints: Legal-link rules used to select the graph.

        Returns:
            Neighbor words in igraph's returned order, or an empty tuple when the word,
            graph, or outgoing moves are unavailable. Parallel relation edges can repeat
            a neighbor; this helper does not deduplicate them.

        Raises:
            pydantic.ValidationError: The word violates LookupWord constraints.
        """
        graph = self._get_graph(edge_constraints)
        word_id = self._word_to_id.get(word)
        if graph is None or word_id is None:
            return ()
        return tuple(
            self._id_to_word[neighbor_id]
            for neighbor_id in graph.neighbors(word_id, mode="out")
        )

    @validate_call(config=CALL_VALIDATION)
    def distance_matrix(
        self,
        start_words: Sequence[LookupWord],
        target_words: Sequence[LookupWord],
        edge_constraints: EdgeConstraints = DEFAULT_EDGE_CONSTRAINTS,
    ) -> Float[np.ndarray, "n_starts n_targets"]:
        """Calculate exact directed move counts for a matrix of endpoint pairs.

        Args:
            start_words: Source words, one per output row. LookupWord converts each
                word once before constructing the matrix.
            target_words: Destination words, one per output column. The same
                conversion applies, preserving order and repeated words.
            edge_constraints: Legal-link rules shared by every requested pair.

        Returns:
            Float32 matrix (len(start_words), len(target_words)), with infinity for
            missing words or unreachable pairs. Empty endpoint lists produce an empty
            dimension. Known identical endpoints have distance zero. When the graph is
            unavailable, equal lowercase strings also receive zero without lookup;
            otherwise even equal strings must have entries in the vertex mapping.

        Raises:
            pydantic.ValidationError: An input word violates LookupWord constraints.
        """
        # Reserve every requested row/column pair, including unavailable or unreachable
        # words.
        distances = np.full(
            (len(start_words), len(target_words)),
            np.inf,
            dtype=np.float32,
        )
        if not start_words or not target_words:
            return distances

        graph = self._get_graph(edge_constraints)
        if graph is None:
            for start_index, start in enumerate(start_words):
                for target_index, target in enumerate(target_words):
                    if start == target:
                        distances[start_index, target_index] = 0.0
            return distances

        # Remember original positions while excluding endpoint words absent from the
        # vertex index.
        source_pairs = [
            (index, word_id)
            for index, word in enumerate(start_words)
            if (word_id := self._word_to_id.get(word)) is not None
        ]
        target_pairs = [
            (index, word_id)
            for index, word in enumerate(target_words)
            if (word_id := self._word_to_id.get(word)) is not None
        ]
        if not source_pairs or not target_pairs:
            return distances

        source_indices, source_ids = zip(*source_pairs, strict=True)
        target_indices, target_ids = zip(*target_pairs, strict=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            valid_distances = graph.distances(
                source=source_ids,
                target=target_ids,
                mode="out",
            )

        # Write computed values back into the original request layout; other cells stay
        # infinite.
        distances[np.ix_(source_indices, target_indices)] = np.asarray(
            valid_distances,
            dtype=np.float32,
        )
        return distances
