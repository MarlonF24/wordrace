"""Find the fewest moves between two words on a graph of legal moves.

The API builds its igraph graph from exported links. The benchmark builds
one from the compact arrays. Once the rules have been applied, both can
ask the same questions using the graph's word IDs.
"""

import warnings
from collections.abc import Sequence
from typing import cast

import igraph as ig
import numpy as np
from search_agent.search.contracts import CollideSearchResult, RegularSearchResult


def _word_path(
    graph: ig.Graph, words: Sequence[str], start: int, target: int
) -> tuple[str, ...]:
    """Translate a shortest path from vertex IDs to words in click order.

    Args:
        graph: Directed links allowed by the game.
        words: Dictionary words in vertex ID order.
        start: ID of the word to start from.
        target: ID of the word to reach.

    Returns:
        Both endpoints and each word in between, or an empty tuple if unreachable.
    """
    # igraph warns when a destination is unreachable. The game expects
    # this outcome, and the empty path already tells the caller what happened.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Couldn't reach some vertices.*",
            category=RuntimeWarning,
        )
        # With vpath, igraph returns one list of vertex IDs per destination.
        paths = cast(
            list[list[int]],
            graph.get_shortest_paths(start, to=target, mode="out", output="vpath"),
        )
    return tuple(words[vertex] for vertex in paths[0])


def regular_route(
    graph: ig.Graph, words: Sequence[str], start: int, target: int
) -> RegularSearchResult | None:
    """Follow outgoing links from start to target and return a shortest path.

    Args:
        graph: Directed links allowed by the game.
        words: Dictionary words in vertex ID order.
        start: ID of the initial word.
        target: ID of the fixed destination.

    Returns:
        The words to visit in order, or None when no route exists.
    """
    path = _word_path(graph, words, start, target)
    return RegularSearchResult(start_path=path) if path else None


def collide_route(
    graph: ig.Graph, words: Sequence[str], start: int, target: int
) -> CollideSearchResult | None:
    """Find a meeting word that takes the fewest moves across both sides together.

    Args:
        graph: Directed links allowed by the game.
        words: Dictionary words in vertex ID order.
        start: Initial word ID on the first side.
        target: Initial word ID on the second side. This side can move too.

    Returns:
        Two shortest paths to the same word. Ties use the lowest word ID.
        Return None if no word is reachable from both sides.
    """
    # Each column describes one possible meeting word. A side can stay
    # at its initial word, contributing zero moves to that column.
    distances = np.asarray(
        graph.distances(source=[start, target], mode="out"), dtype=np.float64
    )
    combined = distances.sum(axis=0)
    meeting = int(combined.argmin())
    if not np.isfinite(combined[meeting]):
        return None

    # Recover only the winning paths. Both follow links in their original direction.
    return CollideSearchResult(
        start_path=_word_path(graph, words, start, meeting),
        target_path=_word_path(graph, words, target, meeting),
    )
