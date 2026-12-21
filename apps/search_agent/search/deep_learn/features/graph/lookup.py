"""Provide graph inputs for arbitrary rule masks using two shared background graphs.

A rule mask is the selection of dictionary fields and parts of speech allowed by
`EdgeConstraints`. A background graph contains all fields and parts of speech for
one word-form setting. Reference words are fixed vertices whose distances help
describe positions in that background graph. Local measurements count neighbours
that remain legal under the particular request's rules.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.features.graph.index import (
    GraphFeatureIndex,
    endpoint_feature_columns,
)
from search_agent.search.deep_learn.features.graph.neighbourhood import (
    TargetNeighbourhood,
)
from search_agent.search.deep_learn.features.graph.paths import PathWitnesses
from search_agent.search.deep_learn.features.rules import (
    RELATION_TAG_SHAPE,
    allowed_tags,
)

ALLOWED_NEIGHBOUR_FEATURE_NAMES = (
    "log_in_degree",
    "log_out_degree",
    "no_predecessors",
    "no_successors",
)


class GraphFeatureSettings(BaseModel, frozen=True):
    """Select inputs that remain defined for every valid set of game rules.

    Attributes:
        landmarks: Number of fixed reference words whose distances are read from
            each background graph. The same ordered references are used for every request.
        witness_references: Number of reference words with labeled path witnesses.
            Zero omits these features. See `PathWitnesses`.
        relation_histograms: Add counts of allowed labeled relations grouped by
            field and POS. See `RelationHistograms` for clipping and duplicates.
        target_neighbourhood: Add bounded observations of legal routes of up to
            three moves near the requested target. Truncation flags distinguish
            incomplete scans from complete scans. See TargetNeighbourhood.
        filtered_local: Include the number of distinct legal predecessors and
            successors of each word, plus indicators that either count is zero.
            Predecessors link to a word. Successors can be reached from that word.
    """

    model_config = ConfigDict(extra="forbid")
    landmarks: int = Field(default=32, ge=1)
    filtered_local: bool = True
    relation_histograms: bool = False
    witness_references: int = Field(default=0, ge=0)
    target_neighbourhood: bool = False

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
        source, target = endpoint_feature_columns(offset)

        # Append independent endpoint blocks in their declared feature order.
        endpoint_widths = (
            len(ALLOWED_NEIGHBOUR_FEATURE_NAMES) if self.filtered_local else 0,
            len(RelationHistograms.names()) if self.relation_histograms else 0,
            len(PathWitnesses.endpoint_names(self.witness_references))
            if self.witness_references
            else 0,
        )
        for width in endpoint_widths:
            source.extend(range(offset, offset + width))
            target.extend(range(offset + width, offset + 2 * width))
            offset += 2 * width
        return source, target


@dataclass
class TaggedNeighbours:
    """Store one direction of adjacency as arrays grouped by the source vertex.

    Attributes:
        offsets: Array of length number_of_vertices + 1. Relations for vertex v
            occupy neighbours[offsets[v]:offsets[v + 1]].
        neighbours: Opposite endpoint ID for each stored relation.
        tags: Integer code for the word form, dictionary field and part of speech
            of each relation. `allowed_tags` selects these codes together so that
            labels from different relations cannot accidentally satisfy one rule.
            Multiple labels can describe the same neighbour. `degree` counts it once.
    """

    offsets: np.ndarray
    neighbours: np.ndarray
    tags: np.ndarray

    def degree(self, vertices: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """Count distinct allowed neighbours. ID -1 represents a missing dictionary word."""
        # Compute each distinct vertex once because batches often repeat a fixed target.
        unique, inverse = np.unique(vertices, return_inverse=True)
        counts = np.zeros(len(unique), dtype=np.float32)
        for position, vertex in enumerate(unique):
            if vertex < 0:
                continue
            section = slice(self.offsets[vertex], self.offsets[vertex + 1])
            selected = self.neighbours[section][allowed[self.tags[section]]]
            counts[position] = len(np.unique(selected))
        # Restore the requested order, including repeated targets and unknown IDs.
        return counts[inverse]


def prepare_tagged_edges(edges_path: Path, output: Path, vertices: int) -> None:
    """Write portable adjacency arrays once, without enumerating rule combinations.

    Files use NumPy's memory-mappable format. Identical endpoint/tag rows are
    collapsed, while distinct labels on the same pair remain available for filtering.
    The output directory must be new or belong to an interrupted identical preparation.
    """
    output.mkdir(parents=True, exist_ok=True)
    positions = {pos.value: index for index, pos in enumerate(WinkPosTag)}
    # Store the joint tag so selecting definition+noun cannot accept a synonym+noun
    # relation combined with a definition+verb relation on the same edge.
    relations = (
        pl.scan_parquet(edges_path)
        .filter(pl.col("source_id") != pl.col("target_id"))
        .select(
            "source_id",
            "target_id",
            (
                (pl.col("lemmatized") * len(SelectableLexicalKey) + pl.col("edge_type"))
                * len(WinkPosTag)
                + pl.col("target_pos").replace_strict(positions, return_dtype=pl.Int32)
            )
            .cast(pl.UInt16)
            .alias("tag"),
        )
        .unique()
        .collect(engine="streaming")
    )

    # A reverse copy makes filtered incoming degree proportional to that word's
    # neighbours rather than requiring a scan over the complete dictionary.
    for direction, source, target in (
        ("out", "source_id", "target_id"),
        ("in", "target_id", "source_id"),
    ):
        ordered = relations.sort(source, target, "tag")
        sources = ordered[source].to_numpy()
        offsets = np.concatenate(
            ([0], np.bincount(sources, minlength=vertices).cumsum())
        ).astype(np.int64)
        np.save(output / f"{direction}_offsets.npy", offsets)
        np.save(
            output / f"{direction}_neighbours.npy",
            ordered[target].to_numpy().astype(np.int32),
        )
        np.save(output / f"{direction}_tags.npy", ordered["tag"].to_numpy())
    (output / "layout.json").write_text(
        json.dumps(
            {
                "fields": [field.value for field in SelectableLexicalKey],
                "positions": [pos.value for pos in WinkPosTag],
                "vertices": vertices,
            },
            indent=2,
        )
    )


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
    """Gather shared background information and rule-filtered local measurements.

    Attributes:
        raw: Distances to/from fixed reference words and groups of mutually
            reachable words in the background graph for displayed words.
        lemma: The same measurements for word base forms, such as eat for eats.
        incoming: Tagged reverse adjacency, memory mapped rather than fully copied.
        outgoing: Tagged forward adjacency, using the same joint-tag definition.
        settings: Number of reference words and whether to count neighbours allowed
            by the current rules. See `GraphFeatureSettings`.
    """

    def __init__(
        self,
        raw: GraphFeatureIndex,
        lemma: GraphFeatureIndex,
        incoming: TaggedNeighbours,
        outgoing: TaggedNeighbours,
        settings: GraphFeatureSettings,
    ) -> None:
        """Bind fixed graph tables and a validated input specification."""
        # Both forms must address the same dictionary words by vertex ID.
        if len(raw.local) != len(lemma.local):
            raise ValueError("Background graphs must share the same vertex IDs.")
        raw.schema(settings.landmarks)
        lemma.schema(settings.landmarks)
        self.raw, self.lemma = raw, lemma
        self.incoming, self.outgoing, self.settings = incoming, outgoing, settings
        self.relations: RelationHistograms | None = None
        self.paths: PathWitnesses | None = None
        self.neighbourhood = TargetNeighbourhood(incoming, outgoing)

    @classmethod
    def load(
        cls, directory: Path, settings: GraphFeatureSettings
    ) -> GraphFeatureLookup:
        """Read shared indices and map compact adjacency files produced during preparation."""
        # Stored label codes depend on enum order. Reject a different vocabulary.
        layout = json.loads((directory / "tagged/layout.json").read_text())
        if layout["fields"] != [
            field.value for field in SelectableLexicalKey
        ] or layout["positions"] != [pos.value for pos in WinkPosTag]:
            raise ValueError(
                "Tagged edge labels differ from the current rule-mask vocabulary."
            )
        # Map adjacency files without copying the complete edge store into RAM.
        incoming, outgoing = (
            TaggedNeighbours(
                *(
                    np.load(
                        directory / "tagged" / f"{direction}_{name}.npy", mmap_mode="r"
                    )
                    for name in ("offsets", "neighbours", "tags")
                )
            )
            for direction in ("in", "out")
        )
        # Retain the requested reference prefix and verify the shared vertex count.
        raw, lemma = (
            _load_background(directory / f"{name}.npz", settings.landmarks)
            for name in ("raw", "lemma")
        )
        if layout["vertices"] != len(raw.local):
            raise ValueError(
                "Tagged edges and backgrounds use different vertex mappings."
            )
        result = cls(raw, lemma, incoming, outgoing, settings)
        if settings.relation_histograms:
            result.relations = RelationHistograms.load(directory / "relations")
        if settings.witness_references:
            result.paths = PathWitnesses.load(directory / "paths")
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

    def pairs(self, pairs: np.ndarray, rules: EdgeConstraints) -> np.ndarray:
        """Compute identical training/serving inputs for any mask, including empty selections."""
        # Background values deliberately keep their unrestricted-graph meaning.
        index = self.lemma if rules.lemmatized else self.raw
        background = index.pairs(pairs, self.settings.landmarks)
        blocks = [background]
        if self.settings.filtered_local:
            values = self.local_values(pairs.ravel(), allowed_tags(rules)).reshape(
                len(pairs), 2, -1
            )
            blocks.extend((values[:, 0], values[:, 1]))
        if self.relations is not None:
            values = self.relations.values(pairs.ravel(), rules).reshape(
                len(pairs), 2, -1
            )
            blocks.extend((values[:, 0], values[:, 1]))
        if self.paths is not None:
            blocks.append(
                self.paths.values(pairs, rules, self.settings.witness_references)
            )
        if self.settings.target_neighbourhood:
            blocks.append(self.neighbourhood.pairs(pairs, rules))
        return np.column_stack(blocks).astype(np.float32)

    def local_values(self, vertices: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """Describe each vertex's distinct permitted incoming/outgoing neighbours."""
        incoming = self.incoming.degree(vertices, allowed)
        outgoing = self.outgoing.degree(vertices, allowed)
        return np.column_stack(
            (np.log1p(incoming), np.log1p(outgoing), incoming == 0, outgoing == 0)
        ).astype(np.float32)

    def bind_target(
        self, target: int, rules: EdgeConstraints
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Reuse per-word measurements within one query, including the fixed target.

        The returned callable accepts source vertex IDs. Its columns match pairs().
        Caches live for this query's rules/target and are discarded with the callable.
        """
        index = self.lemma if rules.lemmatized else self.raw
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
            if len(missing):
                values = self.local_values(missing, allowed)
                local_cache.update(zip(map(int, missing), values))
            return np.stack([local_cache[int(vertex)] for vertex in vertices])

        def predict(sources: np.ndarray) -> np.ndarray:
            """Construct the common graph row from cached endpoint measurements."""
            pairs = np.column_stack((sources, np.full(len(sources), target)))
            blocks = [index.pairs(pairs, self.settings.landmarks)]
            if self.settings.filtered_local:
                blocks.extend(
                    (
                        gather(sources),
                        np.repeat(gather(np.array([target])), len(sources), axis=0),
                    )
                )
            if self.relations is not None:
                values = self.relations.values(pairs.ravel(), rules).reshape(
                    len(sources), 2, -1
                )
                blocks.extend((values[:, 0], values[:, 1]))
            if self.paths is not None:
                blocks.append(
                    self.paths.values(pairs, rules, self.settings.witness_references)
                )
            if neighbourhood is not None:
                blocks.append(neighbourhood(sources))
            return np.column_stack(blocks).astype(np.float32)

        return predict


@dataclass
class RelationHistograms:
    """Memory-map counts of labeled relations for arbitrary rule projections.

    Attributes:
        incoming: Counts indexed by vertex, word form, field and POS for incoming links.
        outgoing: Corresponding outgoing counts. Each joint-labeled neighbour is
            counted once per label, so one neighbour can contribute several times.
            Counts per joint label are clipped at uint16's maximum before storage.
    """

    incoming: np.ndarray
    outgoing: np.ndarray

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
        """Project joint labels through the selected mask, then log-transform counts."""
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


def prepare_relation_histograms(tables: Path, vertices: int) -> None:
    """Convert tagged adjacency into compact per-vertex joint-label counts once."""
    output = tables / "relations"
    output.mkdir(exist_ok=True)
    width = int(np.prod(RELATION_TAG_SHAPE))
    for direction in ("in", "out"):
        path = output / f"{direction}.npy"
        if path.exists():
            continue
        offsets = np.load(tables / "tagged" / f"{direction}_offsets.npy", mmap_mode="r")
        tags = np.load(tables / "tagged" / f"{direction}_tags.npy", mmap_mode="r")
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
        self, target: int, rules: EdgeConstraints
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
        self, target: int, rules: EdgeConstraints
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return a lookup of source IDs to rows under the fixed target and rules."""
        ...
