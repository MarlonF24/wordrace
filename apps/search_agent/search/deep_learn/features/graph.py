"""Precompute directed graph measurements and gather features for arbitrary pairs.

Each GraphFeatureIndex stores measurements for one set of game rules. Building
it traverses the graph. Later word-pair lookups read the saved arrays. The same lookup serves dataset
generation and offline route search, so inference never recomputes components.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import igraph as ig
import numpy as np

# These names define the endpoint-column order shared by preparation and token models.
LOCAL_FEATURE_NAMES = (
    "log_in_degree",
    "log_out_degree",
    "log_scc_size",
    "no_successors",
    "no_predecessors",
    "missing_identity",
)
LOCAL_PAIR_WIDTH = 2 * len(LOCAL_FEATURE_NAMES) + 1
# Each landmark contributes two endpoints × two directions × distance/finite flag.
LANDMARK_PAIR_WIDTH = 8


def landmarks_from_width(width: int) -> int:
    """Calculate how many landmarks are represented by a graph-feature row.

    Local-only features contain LOCAL_PAIR_WIDTH columns. Complete features add
    eight columns per landmark and one final lower-bound column. Other widths
    cannot be interpreted as this format and raise ValueError.
    """
    if width == LOCAL_PAIR_WIDTH:
        return 0
    geometry_width = width - LOCAL_PAIR_WIDTH - 1
    if geometry_width <= 0 or geometry_width % LANDMARK_PAIR_WIDTH:
        raise ValueError("Expected the GraphFeatureIndex column layout.")
    return geometry_width // LANDMARK_PAIR_WIDTH


def endpoint_feature_columns(width: int) -> tuple[list[int], list[int]]:
    """Locate the graph columns describing the source word and the target word.

    Shared same-component and lower-bound columns remain in pair context. Returned
    indices start at the first graph column, before any language-column offset.
    """
    # Assign each word its own measurements in the order written by GraphFeatureIndex.pairs.
    per_endpoint = len(LOCAL_FEATURE_NAMES)
    landmark_values = landmarks_from_width(width) * (LANDMARK_PAIR_WIDTH // 2)
    source = [
        *range(per_endpoint),
        *range(LOCAL_PAIR_WIDTH, LOCAL_PAIR_WIDTH + landmark_values),
    ]
    target = [
        *range(per_endpoint, 2 * per_endpoint),
        *range(
            LOCAL_PAIR_WIDTH + landmark_values, LOCAL_PAIR_WIDTH + 2 * landmark_values
        ),
    ]
    return source, target


@dataclass
class GraphFeatureIndex:
    """Store graph measurements for each word, using its exported vertex ID.

    A landmark is a fixed reference word. Distances from and to these reference
    words help estimate how many directed moves separate another pair of words.
    A strongly connected component is a set of words where every word can reach
    every other word by following outgoing links.

    Attributes:
        local: Float32 matrix with one row per word. Its five columns contain
            log(1 + incoming link count), log(1 + outgoing link count),
            log(1 + number of words in its strongly connected component),
            whether it has no outgoing links, and whether it has no incoming links.
        components: Strong-component identifier for each vertex. Only equality
            between these identifiers has meaning.
        forward: Matrix (vertices, landmarks) of directed distances from each
            landmark to each vertex. Infinity means no such route exists.
        reverse: Matching distances from each vertex to each landmark.
        landmarks: Vertex IDs of the reference words, in matrix-column order.

    Each pair receives six local values for its source word and six for its
    target word. Another value indicates whether the two words belong to the same
    strongly connected component. Each landmark adds four values for each word.
    The final value is log(1 + a proven minimum number of remaining moves), using
    the distance differences described in lower_bound.
    The sixth local value marks an unknown endpoint, represented by ID -1.
    """

    local: np.ndarray
    components: np.ndarray
    forward: np.ndarray
    reverse: np.ndarray
    landmarks: np.ndarray

    @classmethod
    def build(
        cls,
        graph: ig.Graph,
        count: int,
        seed: int,
        selection: Literal["random", "spread"] = "spread",
    ) -> GraphFeatureIndex:
        """Measure a graph and choose distinct landmarks in its largest strong component.

        Args:
            graph: Simple directed graph with stable exported vertex IDs.
            count: Number of reference vertices. Must fit in the largest component.
            seed: Random seed for the first landmark and random selection.
            selection: "random" samples without replacement. "spread" repeatedly
                chooses the vertex furthest from its nearest chosen landmark,
                using the sum of forward and backward distances within the component.

        Returns:
            A reusable index. Selection reads topology, never training labels.
        """
        # Describe each word's incoming/outgoing links and mutually reachable region.
        incoming, outgoing = (
            np.asarray(graph.degree(mode=mode)) for mode in ("in", "out")
        )
        strong = graph.connected_components(mode="strong")
        components = np.asarray(strong.membership, dtype=np.int32)
        sizes = np.asarray(strong.sizes())
        core = np.asarray(strong[int(sizes.argmax())], dtype=np.int64)
        if not 0 < count <= len(core):
            raise ValueError("Landmark count must fit in the largest strong component.")
        local = np.column_stack(
            (
                np.log1p(incoming),
                np.log1p(outgoing),
                np.log1p(sizes[components]),
                outgoing == 0,
                incoming == 0,
            )
        ).astype(np.float32)

        # Keep each computed distance column. Spread selection needs no extra BFS calls.
        rng = np.random.default_rng(seed)
        random_order = rng.choice(core, size=count, replace=False)
        nearest = np.full(len(core), np.inf)
        chosen: list[int] = []
        forward, reverse = [], []
        for index in range(count):
            landmark = int(
                random_order[index]
                if selection == "random" or index == 0
                else core[nearest.argmax()]
            )
            chosen.append(landmark)
            forward.append(
                np.asarray(
                    graph.distances(source=[landmark], mode="out")[0], dtype=np.float32
                )
            )
            reverse.append(
                np.asarray(
                    graph.distances(source=[landmark], mode="in")[0], dtype=np.float32
                )
            )
            nearest = np.minimum(nearest, forward[-1][core] + reverse[-1][core])
            nearest[np.isin(core, chosen)] = -1
        return cls(
            local,
            components,
            np.stack(forward, axis=1),
            np.stack(reverse, axis=1),
            np.asarray(chosen),
        )

    def schema(self, count: int | None = None) -> list[str]:
        """Name columns for all landmarks or a prefix, in the order returned by pairs.

        Args:
            count: Number of leading landmarks to describe. None uses every saved
                landmark. The count must be between one and the saved count.
        """
        # Generate the requested format directly, preserving endpoint and direction order.
        count = len(self.landmarks) if count is None else count
        if not 0 < count <= len(self.landmarks):
            raise ValueError("Requested landmark prefix is outside the saved index.")
        local_names = [
            f"{side}_{name}"
            for side in ("source", "target")
            for name in LOCAL_FEATURE_NAMES
        ] + ["same_strong_component"]
        geometry_names = [
            f"{side}_{direction}_{index}_{kind}"
            for side in ("source", "target")
            for kind in ("log_distance", "reachable")
            for direction in ("from_landmark", "to_landmark")
            for index in range(count)
        ] + ["log_landmark_lower_bound"]
        return local_names + geometry_names

    def lower_bound(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Return directed ALT lower bounds from each known source to one target.

        Only differences between finite distances contribute. A zero bound means
        no informative difference was available, not that the endpoints coincide.
        """
        # Apply the triangle inequality separately in the two directed orientations.
        differences = []
        for left, right in (
            (self.forward[sources], self.forward[target]),
            (self.reverse[target], self.reverse[sources]),
        ):
            valid = np.isfinite(left) & np.isfinite(right)
            delta = np.zeros_like(self.forward[sources])
            np.subtract(right, left, out=delta, where=valid)
            differences.append(delta.max(axis=1))
        return np.maximum(0, np.maximum(*differences))

    def proves_unreachable(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Prove some negative cases using directed landmark reachability.

        If a landmark reaches s but cannot reach t, s cannot reach t. Likewise,
        if t reaches a landmark that s cannot reach, s cannot reach t. False
        means unknown, not reachable. These proofs require this exact graph.
        """
        # A hypothetical source-to-target path must preserve both implications.
        forward = np.isfinite(self.forward[sources]) & ~np.isfinite(
            self.forward[target]
        )
        reverse = ~np.isfinite(self.reverse[sources]) & np.isfinite(
            self.reverse[target]
        )
        return (forward | reverse).any(axis=1)

    def pairs(self, node_pairs: np.ndarray, count: int | None = None) -> np.ndarray:
        """Gather float32 features for ordered (source, target) vertex IDs.

        Args:
            node_pairs: Integer matrix (examples, 2). ID -1 marks an unknown word.
                Other IDs must exist in the indexed graph.
            count: Use the first this many landmarks, or all landmarks when None.
                Prefixes allow controlled eight-versus-32-landmark comparisons.

        Returns:
            Matrix (examples, 14 + 8 * count) in schema order for that prefix.
        """
        # Reject invalid indices rather than silently selecting the wrong graph word.
        count = len(self.landmarks) if count is None else count
        if (
            node_pairs.ndim != 2
            or node_pairs.shape[1] != 2
            or np.any(node_pairs < -1)
            or np.any(node_pairs >= len(self.local))
        ):
            raise ValueError("Expected source/target IDs from this graph, or -1.")
        if not 0 < count <= len(self.landmarks):
            raise ValueError("Requested landmark prefix is outside the saved index.")

        # Gather local properties and explicitly mark missing identities.
        known = node_pairs >= 0
        safe = node_pairs.clip(0)
        local_blocks = []
        for side in range(2):
            values = self.local[safe[:, side]].copy()
            values[~known[:, side]] = 0
            local_blocks.append(np.column_stack((values, ~known[:, side])))
        same = (self.components[safe[:, 0]] == self.components[safe[:, 1]]) & known.all(
            axis=1
        )

        # Distinguish an absent route from a genuine zero distance before logarithms.
        geometry_blocks, geometry = [], []
        for side in range(2):
            distances = np.column_stack(
                (
                    self.forward[safe[:, side], :count],
                    self.reverse[safe[:, side], :count],
                )
            )
            finite = np.isfinite(distances)
            block = np.column_stack((np.log1p(np.where(finite, distances, 0)), finite))
            block[~known[:, side]] = 0
            geometry.append(distances)
            geometry_blocks.append(block)

        # Bound each pair using finite forward differences and reversed backward differences.
        valid = (
            np.isfinite(geometry[0])
            & np.isfinite(geometry[1])
            & known.all(axis=1, keepdims=True)
        )
        delta = np.zeros_like(geometry[0])
        np.subtract(geometry[1], geometry[0], out=delta, where=valid)
        delta[:, count:] *= -1
        bound = np.log1p(delta.max(axis=1).clip(0))
        return np.column_stack((*local_blocks, same, *geometry_blocks, bound)).astype(
            np.float32
        )

    def save(self, path: Path) -> None:
        """Save compressed graph arrays. Keep source fingerprints in the dataset manifest.

        Compression preserves every value and reduces release download/image size.
        Loading uses the same standard NumPy archive format as uncompressed indices.
        """
        np.savez_compressed(
            path,
            local=self.local,
            components=self.components,
            forward=self.forward,
            reverse=self.reverse,
            landmarks=self.landmarks,
        )

    @classmethod
    def load(cls, path: Path) -> GraphFeatureIndex:
        """Read an index created by save without rebuilding graph measurements."""
        with np.load(path, allow_pickle=False) as archive:
            return cls(**{name: archive[name] for name in cls.__dataclass_fields__})
