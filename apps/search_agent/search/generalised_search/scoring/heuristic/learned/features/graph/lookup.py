"""Describe the two words in a search so a model can estimate the moves left.

For training, pairs() accepts a list of word pairs. During a search, bind_target()
keeps the target fixed and reuses measurements as the search tries new words.
Both paths produce the same columns in the same order.

Some columns describe the whole dictionary. For example, each word has a
distance to a set of fixed reference words, called landmarks. Those distances
use all dictionary sections and parts of speech. Other columns depend on the
game. If only nouns are allowed, a link to a verb does not add to the number
of legal next words.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints, LinkLookupConstraints
from search_agent.search.graph.adjacency import (
    RELATION_TAG_SHAPE,
    TaggedNeighbours,
    allowed_tags,
)
from search_agent.search.graph.artifacts import GRAPH_TAGGED_DIRECTORY

from .index import (
    WORD_FORMS,
    GraphFeatureIndex,
    endpoint_graph_feature_columns,
)
from .neighbourhood import (
    TargetNeighbourhood,
)
from .paths import (
    PathWitnesses,
)

ALLOWED_NEIGHBOUR_FEATURE_NAMES = (
    "log_in_degree",
    "log_out_degree",
    "no_predecessors",
    "no_successors",
)
"""Ordered names for legal predecessor/successor counts and zero-degree indicators."""


class GraphFeatureSettings(BaseModel, frozen=True):
    """Select inputs that remain defined for every valid set of game rules."""

    model_config = ConfigDict(extra="forbid")
    landmarks: int = Field(default=32, ge=1)
    """Number of fixed reference words whose distances are read from
    each background graph. The same ordered references are used for every request."""
    filtered_local: bool = True
    """Include the number of distinct legal predecessors and
    successors of each word, plus indicators that either count is zero.
    Predecessors link to a word. Successors can be reached from that word."""
    relation_histograms: bool = False
    """Add counts of allowed labeled relations grouped by
    field and POS. See `RelationHistograms` for clipping and duplicates."""
    witness_references: int = Field(default=0, ge=0)
    """Number of reference words with labeled path witnesses.
    Zero omits these features. See `PathWitnesses`."""
    target_neighbourhood: bool = False
    """Add bounded observations of legal routes of up to
    three moves near the requested target. Truncation flags distinguish
    incomplete scans from complete scans. See TargetNeighbourhood."""

    @model_validator(mode="after")
    def require_reference_prefix(self) -> Self:
        """Keep witness references within the selected background reference prefix."""
        if self.witness_references > self.landmarks:
            raise ValueError(
                "Witness references must fit within the selected background prefix."
            )
        return self

    @property
    def dataset_filename(self) -> str:
        """File containing row-aligned columns for this exact feature selection."""
        suffix = "-relations" if self.relation_histograms else ""
        if self.witness_references:
            suffix += f"-paths{self.witness_references}"
        if self.target_neighbourhood:
            suffix += "-target"
        return f"features-{self.landmarks}-{int(self.filtered_local)}{suffix}.pt"

    @property
    def column_count(self) -> int:
        """Number of graph values per word pair, as declared by column_names()."""
        return len(self.column_names())

    def column_names(self) -> tuple[str, ...]:
        """Name each graph measurement in the order supplied to the model."""
        columns = [
            "background_" + name
            for name in GraphFeatureIndex.column_names(self.landmarks)
        ]
        # Local counts describe neighbours permitted by the requested game rules.
        if self.filtered_local:
            columns.extend(
                f"{side}_allowed_{name}"
                for side in ("source", "target")
                for name in ALLOWED_NEIGHBOUR_FEATURE_NAMES
            )
        # Relation counts describe the selected dictionary fields and parts of speech.
        if self.relation_histograms:
            columns.extend(
                f"{side}_relations_{name}"
                for side in ("source", "target")
                for name in RelationHistograms.names()
            )
        # Stored paths add endpoint measurements and a shared legal-route bound.
        if self.witness_references:
            columns.extend(PathWitnesses.names(self.witness_references))
        if self.target_neighbourhood:
            columns.extend(TargetNeighbourhood.NAMES)
        return tuple(columns)

    def endpoint_columns(self) -> tuple[list[int], list[int]]:
        """Locate source and target values, excluding shared pair measurements.

        Each added block stores source values followed by target values. Its width
        comes from the same component that declares its column names.
        """
        # Begin with the background layout owned by GraphFeatureIndex.
        offset = len(GraphFeatureIndex.column_names(self.landmarks))
        source, target = endpoint_graph_feature_columns(offset)

        # Append independent endpoint blocks in their declared feature order.
        endpoint_widths = (
            len(ALLOWED_NEIGHBOUR_FEATURE_NAMES) if self.filtered_local else 0,
            len(RelationHistograms.names()) if self.relation_histograms else 0,
            len(PathWitnesses.endpoint_names(self.witness_references))
            if self.witness_references
            else 0,
        )

        # Locate both endpoint blocks while preserving the schema order of each measurement family.
        for width in endpoint_widths:
            source.extend(range(offset, offset + width))
            target.extend(range(offset + width, offset + 2 * width))
            offset += 2 * width
        return source, target


def _load_background(path: Path, count: int) -> GraphFeatureIndex:
    """Retain only the requested reference prefix so small models also use less RAM."""
    index = GraphFeatureIndex.load(path)
    index.schema(count)
    return GraphFeatureIndex(
        index.local,
        index.components,
        np.ascontiguousarray(index.forward[:, :count]),
        np.ascontiguousarray(index.reverse[:, :count]),
        index.landmarks[:count].copy(),
    )


class GraphFeatureLookup:
    """Gather shared background information and rule-filtered local measurements."""

    def __init__(
        self,
        raw: GraphFeatureIndex,
        lemma: GraphFeatureIndex,
        incoming: TaggedNeighbours,
        outgoing: TaggedNeighbours,
        settings: GraphFeatureSettings,
    ) -> None:
        """Use the same word IDs for every set of rules.

        Args:
            raw: Distances and connections for the words as displayed.
            lemma: Corresponding measurements for their base forms.
            incoming: Links ending at each word, including the rules for each link.
            outgoing: Links leaving each word.
            settings: Reference count and measurements the model expects.
                Use load() to open the optional files for relation counts or paths.

        Raises:
            ValueError: The two graphs differ in size or lack enough reference words.
        """
        # Both forms must address the same dictionary words by vertex ID.
        if len(raw.local) != len(lemma.local):
            raise ValueError("Background graphs must share the same vertex IDs.")
        raw.schema(settings.landmarks)
        lemma.schema(settings.landmarks)
        self.raw = raw
        self.lemma = lemma
        self.incoming = incoming
        self.outgoing = outgoing
        self.settings = settings
        self.relations: RelationHistograms | None = None
        """Optional labeled-relation histograms used by selected features."""
        self.paths: PathWitnesses | None = None
        """Optional bounded reference-path witnesses."""
        self.neighbourhood = TargetNeighbourhood(incoming, outgoing)
        """Optional observations gathered near each requested target."""

    @classmethod
    def load(
        cls, directory: Path, settings: GraphFeatureSettings
    ) -> GraphFeatureLookup:
        """Open the graph files required by a model.

        Args:
            directory: Folder containing the saved measurements and tagged links.
            settings: Select the first requested reference words and optional tables.

        Returns:
            A lookup that can serve many searches using different rules.

        Raises:
            ValueError: The tables disagree about the number of words, which
                reference words were selected or how many are available.
        """
        # Both numerical features and traversal read the same validated adjacency format.
        incoming, outgoing = (
            TaggedNeighbours.load(directory / GRAPH_TAGGED_DIRECTORY, direction)
            for direction in ("in", "out")
        )
        # Retain the requested reference prefix and verify the shared vertex count.
        raw, lemma = (
            _load_background(directory / f"{name}.npz", settings.landmarks)
            for name in WORD_FORMS
        )

        # Require adjacency vertex IDs to address the same rows as the background measurements.
        if len(incoming.offsets) != len(raw.local) + 1:
            raise ValueError(
                "Tagged edges and backgrounds use different vertex mappings."
            )
        result = cls(raw, lemma, incoming, outgoing, settings)

        # Load optional relation-count tables only when their columns are selected.
        if settings.relation_histograms:
            result.relations = RelationHistograms.load(directory / "relations")

        # Load optional witness tables only when their columns are selected.
        if settings.witness_references:
            result.paths = PathWitnesses.load(directory / "paths")

            # Check that witness references preserve the background indices used during training.
            for form, index in enumerate((raw, lemma)):
                if not np.array_equal(
                    result.paths.references[form, : settings.witness_references],
                    index.landmarks[: settings.witness_references],
                ):
                    raise ValueError(
                        "Path witnesses and background indices use different reference words."
                    )
        return result

    def schema(self) -> tuple[str, ...]:
        """Return the ordered column names declared by this lookup's settings."""
        return self.settings.column_names()

    def pairs(self, pairs: np.ndarray, rules: LinkLookupConstraints) -> np.ndarray:
        """Describe pairs that may have different targets but share the same rules.

        Args:
            pairs: Two columns of word IDs, start then target. A missing word has ID -1.
            rules: Word form, link direction and allowed fields and parts of speech.

        Returns:
            One row per pair in input order. See schema() for the column names.
        """
        # Count each side's legal links under this particular set of rules.
        local = None
        if self.settings.filtered_local:
            counts = self.local_values(pairs.ravel(), allowed_tags(rules))
            local = counts.reshape(len(pairs), 2 * len(ALLOWED_NEIGHBOUR_FEATURE_NAMES))

        # Different targets can have different sets of nearby words.
        nearby = (
            self.neighbourhood.pairs(pairs, rules)
            if self.settings.target_neighbourhood
            else None
        )
        return self._rows(pairs, rules, local, nearby)

    def _rows(
        self,
        pairs: np.ndarray,
        rules: LinkLookupConstraints,
        local: np.ndarray | None,
        nearby: np.ndarray | None,
    ) -> np.ndarray:
        """Put model inputs in the same order for training and live searches.

        Args:
            pairs: Start and target IDs for each row.
            rules: Game rules used for the measurements that depend on allowed links.
            local: Counts and zero flags for both words, if requested.
            nearby: Measurements around each target, if requested.

        Returns:
            The columns declared by GraphFeatureSettings.column_names().
        """
        # Only the word form chooses the background graph. Filtering that
        # graph by the current rules would change the meaning of the distances.
        index = self.lemma if rules.lemmatized else self.raw
        blocks = [index.pairs(pairs, self.settings.landmarks)]
        if local is not None:
            blocks.append(local)

        # A link can appear under two fields. Count it under each field even
        # though the local count above includes the destination just once.
        if self.relations is not None:
            values = self.relations.values(pairs.ravel(), rules)
            blocks.append(values.reshape(len(pairs), 2 * self.relations.width()))

        # A saved path gives an upper bound only when every step is legal.
        if self.paths is not None:
            blocks.append(
                self.paths.values(pairs, rules, self.settings.witness_references)
            )
        if nearby is not None:
            blocks.append(nearby)
        return np.column_stack(blocks).astype(np.float32, copy=False)

    def local_values(self, vertices: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """Describe each vertex's distinct permitted incoming/outgoing neighbours."""
        incoming = self.incoming.degree(vertices, allowed)
        outgoing = self.outgoing.degree(vertices, allowed)
        return np.column_stack(
            (np.log1p(incoming), np.log1p(outgoing), incoming == 0, outgoing == 0)
        ).astype(np.float32)

    def bind_target(
        self, target: int, rules: LinkLookupConstraints
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Prepare to score many starting words against a single target.

        Args:
            target: Word ID to reach, or -1 if the dictionary lacks the target.
            rules: Rules kept fixed throughout this search.

        Returns:
            A function accepting an array of starting IDs. Its rows match
            pairs() for the same words. Discarding the function releases the
            stored measurements for this target and these rules.
        """
        # Prepare the allowed links and the target's surroundings once per query.
        allowed = allowed_tags(rules)
        neighbourhood = (
            self.neighbourhood.bind_target(target, rules)
            if self.settings.target_neighbourhood
            else None
        )
        local_cache: dict[int, np.ndarray] = {}

        def gather(vertices: np.ndarray) -> np.ndarray:
            """Gather exact local values once per discovered word in this query."""
            missing = np.array(
                [
                    vertex
                    for vertex in np.unique(vertices)
                    if int(vertex) not in local_cache
                ],
                dtype=np.int64,
            )

            # Calculate uncached source measurements once for this bound target and rule mask.
            if len(missing):
                values = self.local_values(missing, allowed)
                local_cache.update(zip(map(int, missing), values, strict=True))
            return np.stack([local_cache[int(vertex)] for vertex in vertices])

        def predict(sources: np.ndarray) -> np.ndarray:
            """Return one row per starting ID in the caller's order."""
            pairs = np.column_stack((sources, np.full(len(sources), target)))
            local = None
            if self.settings.filtered_local:
                # The target can appear again as a candidate. Share the same
                # cache for both sides, including repeated sources in one batch.
                local = gather(pairs.ravel()).reshape(
                    len(sources), 2 * len(ALLOWED_NEIGHBOUR_FEATURE_NAMES)
                )

            nearby = neighbourhood(sources) if neighbourhood is not None else None
            return self._rows(pairs, rules, local, nearby)

        return predict


@dataclass
class RelationHistograms:
    """Count links by dictionary field and part of speech for a set of game rules.

    For example, a noun linked from both a definition and a synonym list
    counts twice when both sections are allowed. The tables store each
    combination separately so excluding synonyms removes just that occurrence.
    """

    incoming: np.ndarray
    """Counts indexed by vertex, word form, field and POS for incoming links."""
    outgoing: np.ndarray
    """Corresponding outgoing counts. Each joint-labeled neighbour is
    counted once per label, so one neighbour can contribute several times.
    Counts per joint label are clipped at uint16's maximum before storage."""

    @staticmethod
    def width() -> int:
        """Number of projected counts per word: each field and POS in both directions."""
        return len(RelationHistograms.names())

    @staticmethod
    def names() -> tuple[str, ...]:
        """Declare field/POS order shared by schema, projection and endpoint assignment."""
        return tuple(
            f"{direction}_{kind}_{name.value}"
            for direction in ("in", "out")
            for kind, names in (("field", SelectableLexicalKey), ("pos", WinkPosTag))
            for name in names
        )

    @classmethod
    def load(cls, directory: Path) -> RelationHistograms:
        """Map relation arrays without loading the complete vertex table into RAM."""
        return cls(
            *(
                np.load(directory / f"{name}.npy", mmap_mode="r")
                for name in ("in", "out")
            )
        )

    def values(self, vertices: np.ndarray, rules: EdgeConstraints) -> np.ndarray:
        """Count allowed links into and out of each word.

        Args:
            vertices: Word IDs in the requested order. Missing IDs are negative.
            rules: Which word form, fields and parts of speech to count.

        Returns:
            One row per ID in names() order. Each value is log(1 + count).
            A missing word receives a row of zeros.
        """
        safe = vertices.clip(0)
        mask = allowed_tags(rules).reshape(RELATION_TAG_SHAPE)[int(rules.lemmatized)]
        blocks = []
        for counts in (self.incoming, self.outgoing):
            selected = counts[safe, int(rules.lemmatized)].astype(np.float32) * mask
            blocks.extend(
                (np.log1p(selected.sum(axis=2)), np.log1p(selected.sum(axis=1)))
            )
        result = np.column_stack(blocks)
        result[vertices < 0] = 0
        return result


def prepare_relation_histograms(tables: Path) -> None:
    """Count each kind of link into and out of each word.

    Args:
        tables: Directory containing the saved dictionary links. Write counts
            under relations, skipping directions that already have a complete file.
    """
    output = tables / "relations"
    output.mkdir(exist_ok=True)
    width = int(np.prod(RELATION_TAG_SHAPE))

    # Build independent incoming and outgoing relation-count tables.
    for direction in ("in", "out"):
        path = output / f"{direction}.npy"
        if path.exists():
            continue

        # Each word has two boundaries. The end of one word's links starts the next.
        links = TaggedNeighbours.load(tables / GRAPH_TAGGED_DIRECTORY, direction)
        offsets, tags = links.offsets, links.tags
        vertices = len(offsets) - 1
        temporary = path.with_suffix(".building.npy")
        counts = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.uint16,
            shape=(vertices, *RELATION_TAG_SHAPE),
        )
        # Chunked bincount avoids a full int64 vertex-by-label matrix in memory.
        for start in range(0, vertices, 8192):
            stop = min(vertices, start + 8192)
            source = np.repeat(
                np.arange(stop - start), np.diff(offsets[start : stop + 1])
            )
            selected = tags[offsets[start] : offsets[stop]]
            values = np.bincount(
                source * width + selected, minlength=(stop - start) * width
            )
            counts[start:stop] = values.reshape(counts[start:stop].shape).clip(
                0, np.iinfo(np.uint16).max
            )
        counts.flush()
        del counts
        temporary.replace(path)
        print(f"Relation histograms complete: {direction}", flush=True)


class EmptyGraphFeatures:
    """Supply zero graph columns for models that use language or rules alone."""

    def schema(self) -> tuple[str, ...]:
        """Return the empty column description."""
        return ()

    def bind_target(
        self, target: int, rules: LinkLookupConstraints
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return an empty matrix aligned with each requested source batch."""
        return self.values

    @staticmethod
    def values(vertices: np.ndarray) -> np.ndarray:
        """Return one zero-width row per source vertex."""
        return np.empty((len(vertices), 0), dtype=np.float32)


class GraphFeatures(Protocol):
    """Supply named graph columns and per-target source lookups, including zero columns."""

    def schema(self) -> tuple[str, ...]:
        """Name the columns in prediction order."""
        ...

    def bind_target(
        self, target: int, rules: LinkLookupConstraints
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return a lookup of source IDs to rows under the fixed target and rules."""
        ...
