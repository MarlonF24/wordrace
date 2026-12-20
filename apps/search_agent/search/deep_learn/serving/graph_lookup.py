"""Gather saved graph measurements for words under an exact set of game rules."""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
import polars as pl

from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.features.graph import (
    GraphFeatureIndex,
    landmarks_from_width,
)
from search_agent.search.deep_learn.serving.config import SavedFile, ServingManifest


class GraphFeatureLookup:
    """Keep word identities and the locations of compatible graph measurements.

    Attributes:
        word_ids: Exported graph vertex ID for each known dictionary word.
        columns: Ordered names of the graph measurements expected by the model.
        profiles: Index file for each supported set of game rules. Keys are complete
            EdgeConstraints values, so choosing a profile requires no string labels.
        directory: Directory used to resolve paths in profiles.
        _cached_profile: Last requested rules and loaded index, or None before use.
            A bound search retains its selected index until that search finishes.
    """

    def __init__(
        self,
        word_ids: dict[str, int],
        columns: tuple[str, ...],
        profiles: dict[EdgeConstraints, SavedFile],
        directory: Path,
    ) -> None:
        """Store prepared word IDs, named columns and the supported rule-to-file mapping."""
        self.word_ids = word_ids
        self.columns = columns
        self.profiles = profiles
        self.directory = directory
        self._cached_profile: tuple[EdgeConstraints, GraphFeatureIndex] | None = None

    @classmethod
    def load(cls, manifest: ServingManifest, directory: Path) -> GraphFeatureLookup:
        """Verify the node table and prepare file lookup from a graph serving manifest.

        Node IDs must be unique and contiguous from zero. Graph arrays remain on
        disk until the first search requests their rules. At most one profile is
        retained for reuse, in addition to indices held by active searches.
        """
        # The word-to-ID mapping must agree with the vertex positions in every index.
        if manifest.nodes is None:
            raise ValueError("Graph lookup requires a manifest with a node table.")
        nodes = pl.read_parquet(manifest.nodes.resolve(directory)).sort("node_id")
        words, ids = nodes["word"].to_list(), nodes["node_id"].to_numpy()
        if len(set(words)) != len(words) or not np.array_equal(
            ids, np.arange(len(words))
        ):
            raise ValueError(
                "Serving nodes require unique words and contiguous IDs starting at zero."
            )
        return cls(
            dict(zip(words, ids.tolist())),
            manifest.inputs.graph_columns,
            {profile.constraints: profile.index for profile in manifest.profiles},
            directory,
        )

    def index_for(self, constraints: EdgeConstraints) -> GraphFeatureIndex:
        """Load measurements for the exact rules and validate their column/vertex layout."""
        # A typed mapping selects the file for complete game rules. Another profile
        # would describe different legal moves and cannot replace a missing entry.
        if constraints not in self.profiles:
            raise ValueError(
                "The configured model has no graph measurements for the requested game rules."
            )
        if self._cached_profile is not None and self._cached_profile[0] == constraints:
            return self._cached_profile[1]
        self._cached_profile = None
        index = GraphFeatureIndex.load(
            self.profiles[constraints].resolve(self.directory)
        )

        # The file hash fixes reference-word identities. Names and dimensions
        # additionally check that the loaded arrays fit this word mapping and model.
        count = landmarks_from_width(len(self.columns))
        names = index.schema(count or None)[: len(self.columns)]
        vertices = len(self.word_ids)
        if tuple(names) != self.columns or index.local.shape != (vertices, 5):
            raise ValueError(
                "The graph index differs from the serving input schema or node table."
            )
        if (
            index.components.shape != (vertices,)
            or index.forward.shape != index.reverse.shape
            or index.forward.shape != (vertices, len(index.landmarks))
            or np.any(index.landmarks < 0)
            or np.any(index.landmarks >= vertices)
        ):
            raise ValueError(
                "The graph index contains inconsistent vertex or reference-word arrays."
            )
        self._cached_profile = (constraints, index)
        return index

    def bind_target(
        self, target: str, constraints: EdgeConstraints
    ) -> Callable[[Collection[str]], np.ndarray]:
        """Prepare target identity and index, then gather source batches without traversal.

        The returned matrix follows columns. Unknown words receive ID -1 and the
        explicit missing-word measurements defined by GraphFeatureIndex.pairs.
        """
        # Resolve rules and the target once for all batches belonging to this search.
        index = self.index_for(constraints)
        target_id = self.word_ids.get(target, -1)
        count = landmarks_from_width(len(self.columns))

        def gather(words: Collection[str]) -> np.ndarray:
            """Gather measurements for ordered source-to-target word pairs."""
            # Integer source IDs preserve the same pair format for empty batches.
            sources = np.fromiter(
                (self.word_ids.get(word, -1) for word in words),
                dtype=np.int64,
                count=len(words),
            )
            pairs = np.column_stack(
                (sources, np.full(len(words), target_id, dtype=np.int64))
            )
            return index.pairs(pairs, count or None)[:, : len(self.columns)]

        return gather
