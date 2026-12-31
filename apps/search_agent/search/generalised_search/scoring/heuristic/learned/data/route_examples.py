"""Create training examples for predicting the number of moves left in a race.

Each row describes a starting word, a target and the rules for following links.
The answer is the fewest moves needed to reach the target, or -1 if no route
exists. Following links backwards from the target gives all the answers for
that target in one search.

Call generate(settings) or run this module to write the examples. Workers
save their results under shards/<case number>. Once every case is complete,
the parent process combines them into training, validation and test files.
Importing this module leaves the files untouched.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import multiprocessing
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import Literal, TypedDict

import igraph as ig
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, TypeAdapter
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from search_agent.db import GameMode, SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
)
from search_agent.search.graph.adjacency import (
    TAGGED_LAYOUT_FILENAME,
    prepare_tagged_edges,
)
from search_agent.search.graph.artifacts import (
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
    GRAPH_TAGGED_DIRECTORY,
    GraphIdentity,
    read_graph_nodes,
)
from search_agent.search.network_analysis.analysis import load_network
from search_agent.search.profiles import (
    ALL_LEXICAL_FIELDS,
    ALL_POS,
    COLLIDE_AVAILABLE_POS,
    GLOSSES_ONLY,
    game_profiles,
)

from ..artifacts import (
    sha256_file,
)
from ..evaluation.search_execution import (
    VertexHeuristic,
    search_case,
)
from ..features.assembly import (
    build_cost_features,
)
from ..features.graph.index import (
    WORD_FORMS,
    GraphFeatureIndex,
    background_index_path,
)
from ..features.graph.lookup import (
    ALLOWED_NEIGHBOUR_FEATURE_NAMES,
    GraphFeatureLookup,
    GraphFeatureSettings,
    RelationHistograms,
    prepare_relation_histograms,
)
from ..features.graph.paths import (
    PathWitnesses,
    prepare_path_witnesses,
)
from ..features.schema import (
    COST_FEATURE_COUNT,
)
from .storage import (
    MapCostDataset,
)

# Compare the full set of reference words with its first eight words.
# Saved reference paths use the smaller set in both comparisons.
COMPARISON_LANDMARKS = 8


class SourceCohort(IntEnum):
    """Identify how an example's source word was chosen. Values are saved in kinds.

    UNIFORM samples source words directly. COST_STRATIFIED samples a cost
    before choosing a source at that cost. NEXT_WORD_CHOICES pairs two outgoing
    neighbours of one parent. UNIFORM_FALLBACK replaces a missing neighbour choice
    with an ordinary random source. SEARCH_FRONTIER samples words scored during
    an actual teacher-guided search. Reports keep these populations separate.
    """

    UNIFORM = 0
    """Source word sampled directly from the vocabulary."""
    COST_STRATIFIED = 1
    """Source sampled after choosing its exact route-cost group."""
    NEXT_WORD_CHOICES = 2
    """Two next-word choices from a shared parent, used for ranking."""
    UNIFORM_FALLBACK = 3
    """Random source replacing an unavailable next-word choice."""
    SEARCH_FRONTIER = 4
    """Source observed while the teacher scores an actual search frontier."""


def collect_scored_words(
    observed: list[int], rng: np.random.Generator, vertices: np.ndarray
) -> None:
    """Remember some words the teacher model considered during a real search.

    Args:
        observed: Word IDs already sampled for this target. Append until the list is full.
        rng: Generator for this case. Each batch is sampled without replacement.
        vertices: Word IDs in the current batch. A word can recur across batches.
    """
    # Limit each batch so the list can include decisions later in the search.
    remaining = 8192 - len(observed)
    if remaining > 0:
        count = min(256, len(vertices), remaining)
        # Search can supply an unordered set. The same seed must choose the
        # same word IDs when another Python process takes over a case.
        observed.extend(rng.choice(np.sort(vertices), count, replace=False).tolist())


class ExampleMetadata(TypedDict):
    """Describe rows without trying to recover word identities from their vectors."""

    dataset_sha256: str
    """Content hash of the matching base feature/label file."""
    node_pairs: torch.Tensor
    """Integer tensor (rows, 2), with exported source ID then target ID."""
    profile_ids: torch.Tensor
    """Rule-case ID for each row, matching `RuleCase.identifier`."""
    profiles: list[str]
    """String rule-case IDs in `RuleCase.identifier` order. The stored
    field name is shared with existing datasets. It does not limit serving rules."""
    kinds: torch.Tensor
    """SourceCohort code describing how each row's source word was chosen."""
    ranking_partner: torch.Tensor
    """Row index of the other next-word choice from the same
    parent, goal and rules. A row points to itself without a comparison."""
    ranking_parent: torch.Tensor
    """Exported vertex ID of that shared parent, or -1 without
    a recorded comparison. Both candidate words are its outgoing neighbours."""


def sample_goal_rows(
    graph: ig.Graph,
    goal: int,
    count: int,
    rng: np.random.Generator,
    costs_to_target: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample starting words and label their distances to one target.

    Args:
        graph: Directed links allowed by the case, including isolated words.
        goal: Target's word ID.
        count: Number of examples. Each group of eight includes four random
            starts, two sampled by distance and two possible next moves.
        rng: Random generator for this case. A word may be sampled more than once.
        costs_to_target: Optional distances indexed by word ID, with infinity
            for unreachable words. Omit to calculate them here.

    Returns:
        Source IDs, distances (-1 for unreachable), sampling methods, partner
        row numbers and parent word IDs. A row outside a pair points to itself
        and has parent -1. A direct move to the target has distance zero left.

    Raises:
        ValueError: The number of examples is not a positive multiple of eight.
    """
    if count < 8 or count % 8:
        raise ValueError("Each target needs a positive multiple of eight examples.")

    # Use one backward search for all candidate starts, including the next moves.
    if costs_to_target is None:
        costs_to_target = np.asarray(
            graph.distances(source=[goal], mode="in")[0], dtype=np.float32
        )

    # Ordinary starts exclude the target. A next move can still finish the race.
    pool = np.delete(np.arange(len(costs_to_target)), goal)
    random_count, balanced_count = count // 2, count // 4
    sources = rng.choice(pool, size=random_count).tolist()
    reachable = np.isfinite(costs_to_target[pool])
    observed = np.unique(costs_to_target[pool][reachable])

    # Spread the difficult cohort over observed costs without altering the random cohort.
    for _ in range(balanced_count):
        candidates = (
            pool[costs_to_target[pool] == rng.choice(observed)]
            if len(observed)
            else pool
        )
        sources.append(int(rng.choice(candidates)))
    kinds = [SourceCohort.UNIFORM] * random_count + [
        SourceCohort.COST_STRATIFIED
    ] * balanced_count
    partners = list(range(count))
    parent_ids = np.full(count, -1, dtype=np.int64)

    # Compare two choices from one parent, using the same reverse-BFS labels for both.
    parents = rng.choice(len(sources), size=count // 8, replace=False)
    for parent in parents:
        neighbours = np.asarray(
            graph.neighbors(sources[parent], mode="out"), dtype=np.int64
        )
        if len(neighbours):
            best = int(neighbours[np.argmin(costs_to_target[neighbours])])
            other_choices = neighbours[neighbours != best]
            other = int(rng.choice(other_choices)) if len(other_choices) else best
            position = len(sources)
            partners[position], partners[position + 1] = position + 1, position
            parent_ids[position : position + 2] = sources[parent]
            sources.extend((best, other))
            kinds.extend(
                (SourceCohort.NEXT_WORD_CHOICES, SourceCohort.NEXT_WORD_CHOICES)
            )
        else:
            sources.extend(rng.choice(pool, size=2).tolist())
            kinds.extend((SourceCohort.UNIFORM_FALLBACK, SourceCohort.UNIFORM_FALLBACK))
    source_ids = np.asarray(sources, dtype=np.int64)
    labels = costs_to_target[source_ids]
    return (
        source_ids,
        np.where(np.isfinite(labels), labels, -1),
        np.asarray(kinds, dtype=np.int8),
        np.asarray(partners, dtype=np.int64),
        parent_ids,
    )


class RuleCase(BaseModel):
    """One set of allowed moves and the dataset that receives its examples.

    A family selects dictionary fields and parts of speech. For example, a
    family can allow only nouns in definitions. Both word forms and all link
    directions in that family stay together so testing measures unfamiliar rules.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    identifier: NonNegativeInt
    """Stable numeric case ID used in row metadata and file names."""
    family_identifier: NonNegativeInt
    """Cases in this family use the same random seed when choosing targets."""
    cohort: Literal["standard", "single_field", "single_pos", "mixed", "empty"]
    """Explicit source of the family, used for evaluation selection."""
    stage: Literal["training", "validation", "test"]
    """Training includes known-rule target partitions. Validation/test cases
    contain rule families absent from training and from each other."""
    constraints: LinkLookupConstraints
    """Complete allowed field/POS masks, word form and traversal direction."""
    target_count: int = Field(ge=3)
    """Number of shared goal IDs sampled for this case. Random
    training masks use fewer targets so more distinct masks fit the budget."""


class RouteExampleSettings(BaseSettings):
    """Locate archived inputs and choose the size of one reproducible experiment round."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    graph_dir: Path
    """Corrected node/edge Parquets used for exact route labels."""
    embeddings: Path
    """Vertex-aligned language vectors used by the language controls."""
    background_dir: Path
    """Existing regular-all-raw/lemma directories with index.npz."""
    output_dir: Path
    """New or interrupted directory containing frozen inputs and shards."""
    goals: int = Field(default=128, ge=3)
    """Distinct goals shared across rule cases, split by target during fitting."""
    rows_per_goal: int = Field(default=64, ge=8, multiple_of=8)
    """Number of examples per goal/case, divisible by eight."""
    landmarks: int = Field(default=32, ge=1)
    """Reference count available in the shared background indices."""
    mixed_training_families: int = Field(default=32, ge=0)
    """Additional multi-field masks alongside standard and single-field cases."""
    heldout_families: int = Field(default=8, ge=1)
    """New mask families for each of validation and final test."""
    rules_path: Path | None = None
    """Optional frozen RuleCase list for a final fresh-target assessment."""
    exclude_goals: Path | None = None
    """Optional saved goal IDs excluded when sampling fresh targets."""
    seed: int = 3127
    """Seed for frozen masks, goals and row sampling."""
    shared_tables: Path | None = None
    """Read-only existing background/tagged arrays copied without recomputing graph measurements."""
    include_relation_histograms: bool = False
    """Prepare projected relation-count feature comparisons."""
    include_path_witnesses: bool = False
    """Add bounded, labeled reference paths that can be
    checked against arbitrary request masks. See features.graph.paths.PathWitnesses."""
    teacher_model: Path | None = None
    """Frozen graph-only teacher used to collect examples from actual searches."""
    traced_targets_per_rule: int = Field(default=0, ge=0)
    """For this many targets per case, replace the first quarter of all rows
    with words scored by the teacher when it finds candidates."""


def validate_rule_cases(cases: list[RuleCase]) -> list[RuleCase]:
    """Reject duplicate IDs and field/POS families crossing dataset stages."""
    # Family membership is independent of word form and traversal orientation.
    identities = [case.identifier for case in cases]
    if len(set(identities)) != len(identities):
        raise ValueError("Rule-case identifiers must be unique.")
    stages: dict[
        tuple[frozenset[SelectableLexicalKey], frozenset[WinkPosTag]], str
    ] = {}

    # Keep each field/POS family in one dataset stage across forms and directions.
    for case in cases:
        family = (
            case.constraints.available_lexical_fields,
            case.constraints.available_pos,
        )
        previous = stages.setdefault(family, case.stage)
        if previous != case.stage:
            raise ValueError(
                "A field/POS family cannot cross training, validation and test stages."
            )
    return cases


def rule_cases(settings: RouteExampleSettings) -> list[RuleCase]:
    """Choose rule families before seeing which word pairs they connect.

    Args:
        settings: Counts and random seed, or a rules_path containing explicit cases.

    Returns:
        Cases in file order or generation order, with stable numeric IDs.

    Raises:
        ValueError: A case is malformed, an ID repeats or two stages share a family.
    """

    # Honor an explicitly frozen case list before generating additional rule families.
    if settings.rules_path is not None:
        cases = TypeAdapter(list[RuleCase]).validate_json(
            settings.rules_path.read_bytes()
        )
        return validate_rule_cases(cases)

    # Group both forms together so a held-out field/POS mask cannot leak via its other form.
    families: list[tuple[str, str, EdgeConstraints, int]] = []
    seen: set[EdgeConstraints] = set()
    for rules in game_profiles().values():
        family = rules.model_copy(update={"lemmatized": False})
        if family not in seen:
            families.append(("training", "standard", family, min(128, settings.goals)))
            seen.add(family)

    # Include individual dictionary fields so training covers sparse field selections.
    for index, field in enumerate(SelectableLexicalKey):
        family = EdgeConstraints(
            lemmatized=False,
            available_lexical_fields=frozenset({field}),
            available_pos=ALL_POS if index % 2 == 0 else COLLIDE_AVAILABLE_POS,
        )
        if family not in seen:
            families.append(
                ("training", "single_field", family, min(64, settings.goals))
            )
            seen.add(family)

    # Include individual token parts of speech under broad and gloss-only fields.
    for pos in WinkPosTag:
        for fields in (ALL_LEXICAL_FIELDS, GLOSSES_ONLY):
            family = EdgeConstraints(
                lemmatized=False,
                available_lexical_fields=fields,
                available_pos=frozenset({pos}),
            )
            if family not in seen:
                families.append(
                    ("training", "single_pos", family, min(16, settings.goals))
                )
                seen.add(family)
    # Mix sparse/dense field choices and both familiar and new POS restrictions.
    rng = np.random.default_rng(settings.seed)
    fields, positions = list(SelectableLexicalKey), list(WinkPosTag)
    stages = (
        ["training"] * settings.mixed_training_families
        + ["validation"] * settings.heldout_families
        + ["test"] * settings.heldout_families
    )

    # Sample additional masks separately for training and held-out rule families.
    for stage in stages:
        while True:
            field_probability = rng.uniform(0.1, 0.9)
            pos_probability = rng.uniform(0.05, 0.95)
            selected_fields = frozenset(
                field for field in fields if rng.random() < field_probability
            )
            selected_pos = frozenset(
                pos for pos in positions if rng.random() < pos_probability
            )
            if not selected_fields or not selected_pos:
                continue
            family = EdgeConstraints(
                lemmatized=False,
                available_lexical_fields=selected_fields,
                available_pos=selected_pos,
            )
            if family not in seen:
                seen.add(family)
                families.append(
                    (
                        stage,
                        "mixed",
                        family,
                        min(32, settings.goals)
                        if stage == "training"
                        else min(128, settings.goals),
                    )
                )
                break
    # Empty masks remain valid requests and must have defined labels and input flags.
    for family in (
        EdgeConstraints(available_lexical_fields=frozenset()),
        EdgeConstraints(available_pos=frozenset()),
    ):
        families.append(("training", "empty", family, min(16, settings.goals)))

    # A family enters one stage before expanding its word forms and traversal directions.
    cases: list[RuleCase] = []
    for family_id, (stage, cohort, family, target_count) in enumerate(families):
        for form in (False, True):
            # Expand each family into traversal directions while retaining its shared stage assignment.
            for direction in EdgeDirection:
                cases.append(
                    RuleCase.model_validate(
                        {
                            "identifier": len(cases),
                            "family_identifier": family_id,
                            "cohort": cohort,
                            "stage": stage,
                            "constraints": LinkLookupConstraints.from_rules(
                                family.model_copy(update={"lemmatized": form}),
                                direction,
                            ),
                            "target_count": target_count,
                        }
                    )
                )
    return validate_rule_cases(cases)


def prepare_tables(settings: RouteExampleSettings, vertices: int) -> None:
    """Prepare graph measurements shared by all cases before starting workers.

    Args:
        settings: Paths to the graph, existing measurements and output directory.
            Optional features determine which extra tables to build.
        vertices: Number of words in the graph, including words with no links.

    Raises:
        ValueError: Shared measurements belong to a different graph or have
            the wrong number of rows for the word IDs in this export.
    """
    tables = settings.output_dir / "tables"
    tables.mkdir(exist_ok=True)
    # Reuse immutable arrays while keeping new relation files in this round's directory.
    if settings.shared_tables is not None:
        origin = json.loads((settings.shared_tables.parent / "inputs.json").read_text())
        for name, filename in (
            ("nodes_sha256", GRAPH_NODES_FILENAME),
            ("edges_sha256", GRAPH_EDGES_FILENAME),
        ):
            if origin[name] != sha256_file(settings.graph_dir / filename):
                raise ValueError("Shared tables describe a different dictionary graph.")
        shutil.copytree(settings.shared_tables, tables, dirs_exist_ok=True)

    # Reuse copied backgrounds or load the two unrestricted word-form indices.
    for name in WORD_FORMS:
        target = tables / f"{name}.npz"
        if not target.exists():
            index = GraphFeatureIndex.load(
                background_index_path(settings.background_dir, name)
            )
            if len(index.local) != vertices:
                raise ValueError(
                    "Background arrays differ from the exported vertex mapping."
                )
            index.save(target)

    # The adjacency writer publishes its layout only after both directions are complete.
    if not (tables / GRAPH_TAGGED_DIRECTORY / TAGGED_LAYOUT_FILENAME).exists():
        prepare_tagged_edges(
            settings.graph_dir / GRAPH_EDGES_FILENAME,
            tables / GRAPH_TAGGED_DIRECTORY,
            GraphIdentity.read(settings.graph_dir),
        )

    # Prepare optional relation counts only when the selected feature comparisons need them.
    if settings.include_relation_histograms:
        prepare_relation_histograms(tables)

    # Prepare rule-checkable reference paths for the requested witness comparisons.
    if settings.include_path_witnesses:
        prepare_path_witnesses(
            settings.graph_dir, tables, min(COMPARISON_LANDMARKS, settings.landmarks)
        )


def feature_variants(settings: RouteExampleSettings) -> list[GraphFeatureSettings]:
    """List the comparisons to save for each stage of the experiment.

    Args:
        settings: Number of reference words and optional measurements to include.

    Returns:
        Settings for one file per comparison. Use the same rows when changing
        the number of reference words or adding counts of allowed links.
    """
    counts = sorted({min(COMPARISON_LANDMARKS, settings.landmarks), settings.landmarks})
    result = [
        GraphFeatureSettings(landmarks=count, filtered_local=local)
        for count in counts
        for local in (False, True)
    ]
    if settings.include_relation_histograms:
        result.extend(
            GraphFeatureSettings(
                landmarks=count, filtered_local=False, relation_histograms=True
            )
            for count in counts
        )
    if settings.include_path_witnesses:
        result.extend(
            GraphFeatureSettings(
                landmarks=count,
                filtered_local=False,
                witness_references=min(COMPARISON_LANDMARKS, count),
            )
            for count in counts
        )
        if settings.include_relation_histograms:
            result.append(
                GraphFeatureSettings(
                    landmarks=settings.landmarks,
                    filtered_local=False,
                    relation_histograms=True,
                    witness_references=min(COMPARISON_LANDMARKS, settings.landmarks),
                )
            )
    return result


def assemble(settings: RouteExampleSettings, cases: list[RuleCase], stage: str) -> None:
    """Combine the completed rule cases for one stage, preserving row order.

    Args:
        settings: Location of the case files and the feature choices to compare.
        cases: Cases in the order in which their rows should appear.
        stage: Group to save, such as training. Skip absent or completed groups.

    Write the labels, word IDs and feature files under the stage directory.
    The same row number must describe the same example in every file.
    Write ready.json last so an interrupted assembly can be repeated.
    """
    directory = settings.output_dir / stage
    directory.mkdir(exist_ok=True)

    # Reuse a completed dataset stage instead of replacing its frozen rows.
    if (directory / "ready.json").exists():
        return
    selected = [case for case in cases if case.stage == stage]

    # Leave absent stages without an empty dataset artifact.
    if not selected:
        return
    counts = [case.target_count * settings.rows_per_goal for case in selected]
    offsets = np.concatenate(([0], np.cumsum(counts)))
    rows = int(offsets[-1])
    base = np.lib.format.open_memmap(
        directory / "base.npy",
        mode="w+",
        dtype=np.float32,
        shape=(rows, COST_FEATURE_COUNT),
    )
    labels: list[torch.Tensor] = []
    pairs: list[torch.Tensor] = []
    kinds: list[torch.Tensor] = []
    partners: list[torch.Tensor] = []
    parents: list[torch.Tensor] = []
    profiles: list[torch.Tensor] = []

    # Copy each case shard into its assigned contiguous dataset section.
    for position, case in enumerate(selected):
        shard = settings.output_dir / "shards" / str(case.identifier)
        section = slice(offsets[position], offsets[position + 1])
        base[section] = np.load(shard / "base.npy", mmap_mode="r")
        payload = torch.load(shard / "examples.pt", weights_only=True)
        labels.append(payload["labels"])
        pairs.append(payload["node_pairs"])
        kinds.append(payload["kinds"])
        partners.append(payload["ranking_partner"] + int(offsets[position]))
        parents.append(payload["ranking_parent"])
        profiles.append(
            torch.full((counts[position],), case.identifier, dtype=torch.int64)
        )
    base.flush()
    MapCostDataset(torch.from_numpy(base), torch.cat(labels)).save(
        directory / "dataset.pt"
    )
    digest = sha256_file(directory / "dataset.pt")
    torch.save(
        {
            "dataset_sha256": digest,
            "node_pairs": torch.cat(pairs),
            "kinds": torch.cat(kinds),
            "ranking_partner": torch.cat(partners),
            "ranking_parent": torch.cat(parents),
            "profile_ids": torch.cat(profiles),
            "profiles": [str(case.identifier) for case in cases],
        },
        directory / "examples.pt",
    )

    # Each ablation uses its own lower bound, including the eight-reference control.
    for feature_settings in feature_variants(settings):
        schema = feature_settings.column_names()
        path = directory / feature_settings.dataset_filename
        matrix = np.lib.format.open_memmap(
            path.with_suffix(".npy"),
            mode="w+",
            dtype=np.float32,
            shape=(rows, len(schema)),
        )

        # Align optional feature blocks with the same case sections as the base rows.
        for position, case in enumerate(selected):
            shard = settings.output_dir / "shards" / str(case.identifier)
            section = slice(offsets[position], offsets[position + 1])
            blocks = [
                np.load(
                    shard / f"background-{feature_settings.landmarks}.npy",
                    mmap_mode="r",
                )
            ]

            # Append rule-filtered local measurements in the declared feature-column order.
            if feature_settings.filtered_local:
                blocks.append(np.load(shard / "local.npy", mmap_mode="r"))

            # Append endpoint relation counts when this feature comparison includes them.
            if feature_settings.relation_histograms:
                blocks.append(np.load(shard / "relations.npy", mmap_mode="r"))

            # Append bounded reference-path measurements when witnesses are enabled.
            if feature_settings.witness_references:
                blocks.append(np.load(shard / "paths.npy", mmap_mode="r"))
            matrix[section] = np.column_stack(blocks)
        matrix.flush()
        torch.save(
            {
                "dataset_sha256": digest,
                "features": torch.from_numpy(matrix),
                "schema": list(schema),
                "feature_scope": "unrestricted_background_plus_rule_filtered_local",
                "spec": feature_settings.model_dump(),
            },
            path,
        )
        del matrix
        path.with_suffix(".npy").unlink()
    (directory / "ready.json").write_text(
        json.dumps({"rows": rows, "dataset_sha256": digest})
    )


class GenerationInputs(BaseModel, frozen=True, extra="forbid"):
    """Identify the files, rules and code that produced a directory of examples.

    A worker count affects only scheduling. Changing the graph, teacher or
    excluded targets can change the answers even if all paths stay the same.
    """

    settings: RouteExampleSettings
    cases: list[RuleCase]
    nodes_sha256: str
    edges_sha256: str
    embeddings_sha256: str
    teacher_sha256: str | None
    excluded_goals_sha256: str | None
    generator_sha256: str
    features_sha256: str


def _select_goals(settings: RouteExampleSettings) -> np.ndarray:
    """Choose targets once so all workers use the same word IDs.

    Args:
        settings: Paths to the prepared tables and any previously used targets,
            plus the requested number of targets and the random seed.

    Returns:
        Distinct word IDs. Most have at least one incoming link. The remaining
        slots also give isolated words a chance to appear.

    Raises:
        ValueError: Too few words remain after excluding earlier targets.
    """
    # The first column counts incoming links on a logarithmic scale.
    # A positive value in either word form makes the word a preferred target.
    incoming: list[np.ndarray] = []
    for form in WORD_FORMS:
        with np.load(settings.output_dir / "tables" / f"{form}.npz") as index:
            incoming.append(index["local"][:, 0] > 0)
    has_incoming = np.logical_or.reduce(incoming)

    # Exclude old targets from both draws, including the unrestricted draw.
    pool = np.arange(len(has_incoming))
    if settings.exclude_goals is not None:
        pool = np.setdiff1d(pool, np.load(settings.exclude_goals))
    if len(pool) < settings.goals:
        raise ValueError(
            f"Requested {settings.goals} targets but only {len(pool)} words remain."
        )

    # Reserve at least one slot for the unrestricted draw, even in small tests.
    candidates = pool[has_incoming[pool]]
    preferred_count = min(
        len(candidates), settings.goals - max(1, settings.goals // 10)
    )
    rng = np.random.default_rng(settings.seed)
    chosen = rng.choice(candidates, preferred_count, replace=False)
    remainder = rng.choice(
        np.setdiff1d(pool, chosen), settings.goals - preferred_count, replace=False
    )
    return np.concatenate((chosen, remainder))


def generate(settings: RouteExampleSettings, *, workers: int = 1) -> None:
    """Create or resume a dataset, then combine the completed cases once.

    Args:
        settings: Graph, rules and output directory for this experiment.
        workers: Maximum number of processes for computing labels. One runs
            in the current process. The worker count can change on restart.

    Write inputs.json before any case files. Each worker writes to a separate
    case directory. A restart can skip cases that already have complete.json.
    The top-level ready.json appears after all requested stages are assembled.

    Raises:
        ValueError: The inputs differ from an earlier run in the directory,
            or the graph, rules or target counts are inconsistent.
    """
    root = settings.output_dir
    root.mkdir(parents=True, exist_ok=True)

    # Validate the graph once before workers use word numbers to look up rows.
    graph = GraphIdentity.read(settings.graph_dir)
    graph.verify_nodes(settings.graph_dir / GRAPH_NODES_FILENAME)
    graph.verify_edges(settings.graph_dir / GRAPH_EDGES_FILENAME)
    provenance = settings.background_dir / "cached-index-provenance.json"
    if (
        provenance.exists()
        and GraphIdentity.model_validate_json(provenance.read_bytes()) != graph
    ):
        raise ValueError(
            "Background indices were built from a different graph snapshot."
        )

    # Compare parsed sets of rules. JSON can list the same fields in a
    # different order when the process restarts.
    cases = rule_cases(settings)
    if not cases or any(case.target_count > settings.goals for case in cases):
        raise ValueError(
            "Supply at least one rule case and enough goals for every case."
        )
    inputs = GenerationInputs(
        settings=settings,
        cases=cases,
        nodes_sha256=graph.nodes_sha256,
        edges_sha256=graph.edges_sha256,
        embeddings_sha256=sha256_file(settings.embeddings),
        teacher_sha256=sha256_file(settings.teacher_model)
        if settings.teacher_model
        else None,
        excluded_goals_sha256=sha256_file(settings.exclude_goals)
        if settings.exclude_goals
        else None,
        generator_sha256=sha256_file(Path(__file__)),
        features_sha256=sha256_file(Path(inspect.getfile(GraphFeatureLookup))),
    )
    manifest = root / "inputs.json"
    if manifest.exists():
        if GenerationInputs.model_validate_json(manifest.read_bytes()) != inputs:
            raise ValueError(
                f"Inputs differ from {manifest}. Choose a new output directory."
            )
        if (root / "ready.json").exists():
            return
    else:
        manifest.write_text(inputs.model_dump_json(indent=2))

    # Prepare the shared files before any process starts reading them.
    prepare_tables(settings, graph.vertex_count)
    goals_path = root / "goals.npy"
    if not goals_path.exists():
        np.save(goals_path, _select_goals(settings))

    # Case IDs determine both random seeds and file locations. Redistributing
    # unfinished cases across workers leaves completed results untouched.
    pending = [
        case
        for case in cases
        if not (root / "shards" / str(case.identifier) / "complete.json").exists()
    ]
    count = min(workers, len(pending))
    if count > 1:
        with ProcessPoolExecutor(
            count,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=torch.set_num_threads,
            initargs=(1,),
        ) as pool:
            jobs = [
                pool.submit(_generate_cases, settings, pending[i::count])
                for i in range(count)
            ]
            for job in jobs:
                job.result()
    elif pending:
        _generate_cases(settings, pending)

    # Keep case order independent of the order in which the workers finished.
    for stage in dict.fromkeys(case.stage for case in cases):
        assemble(settings, cases, stage)
    (root / "ready.json").write_text(
        json.dumps({"cases": len(cases), "goals": settings.goals})
    )


def _generate_cases(settings: RouteExampleSettings, cases: list[RuleCase]) -> None:
    """Save labels, word IDs and model inputs for one worker's cases.

    Args:
        settings: Shared graph and target files prepared by generate.
        cases: Unfinished cases assigned exclusively to this process.

    Each case gets its own directory. An error leaves the current case
    without a completion marker so the next run will calculate it again.
    """
    # The saved node list uses the same IDs as the graph and the language vectors.
    root = settings.output_dir
    goals = np.load(root / "goals.npy")
    embeddings = np.load(settings.embeddings, mmap_mode="r")
    words = (
        read_graph_nodes(settings.graph_dir / GRAPH_NODES_FILENAME)["word"].to_list()
        if settings.teacher_model
        else []
    )
    word_ids = {word: index for index, word in enumerate(words)}

    # Load these large arrays once per worker, then reuse them for each case.
    tables = GraphFeatureLookup.load(
        root / "tables", GraphFeatureSettings(landmarks=settings.landmarks)
    )
    prefix = GraphFeatureLookup(
        tables.raw,
        tables.lemma,
        tables.incoming,
        tables.outgoing,
        GraphFeatureSettings(
            landmarks=min(COMPARISON_LANDMARKS, settings.landmarks),
            filtered_local=False,
        ),
    )
    histograms = (
        RelationHistograms.load(root / "tables/relations")
        if settings.include_relation_histograms
        else None
    )
    witnesses = (
        PathWitnesses.load(root / "tables/paths")
        if settings.include_path_witnesses
        else None
    )
    teacher = None

    # Load the optional teacher once before collecting examples from its searches.
    if settings.teacher_model is not None:
        from ..models.bundles import (
            load_inference,
        )

        teacher = load_inference(
            settings.teacher_model,
            torch.device("cpu"),
            expected_graph_columns=tuple(
                "background_" + name for name in tables.raw.schema(settings.landmarks)
            ),
        )

    # Each rule case needs its own graph for exact distances. The reference
    # distances used by the model stay the same across all field selections.
    for case in cases:
        shard = root / "shards" / str(case.identifier)
        shard.mkdir(parents=True, exist_ok=True)

        started = time.monotonic()
        graph = load_network(
            case.constraints,
            settings.graph_dir,
            direction=case.constraints.edge_direction,
        )
        rows = case.target_count * settings.rows_per_goal
        base = np.lib.format.open_memmap(
            shard / "base.npy",
            mode="w+",
            dtype=np.float32,
            shape=(rows, COST_FEATURE_COUNT),
        )
        full = np.lib.format.open_memmap(
            shard / f"background-{settings.landmarks}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(rows, len(tables.raw.schema(settings.landmarks))),
        )
        small = (
            np.lib.format.open_memmap(
                shard
                / f"background-{min(COMPARISON_LANDMARKS, settings.landmarks)}.npy",
                mode="w+",
                dtype=np.float32,
                shape=(rows, len(prefix.schema())),
            )
            if settings.landmarks > COMPARISON_LANDMARKS
            else full
        )
        relation_rows = (
            np.lib.format.open_memmap(
                shard / "relations.npy",
                mode="w+",
                dtype=np.float32,
                shape=(rows, 2 * RelationHistograms.width()),
            )
            if histograms
            else None
        )
        path_rows = (
            np.lib.format.open_memmap(
                shard / "paths.npy",
                mode="w+",
                dtype=np.float32,
                shape=(
                    rows,
                    len(
                        PathWitnesses.names(
                            min(COMPARISON_LANDMARKS, settings.landmarks)
                        )
                    ),
                ),
            )
            if witnesses
            else None
        )
        # The local file holds the allowed link counts and zero flags for both words.
        local = np.lib.format.open_memmap(
            shard / "local.npy",
            mode="w+",
            dtype=np.float32,
            shape=(rows, 2 * len(ALLOWED_NEIGHBOUR_FEATURE_NAMES)),
        )
        pairs: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        kinds: list[np.ndarray] = []
        partners: list[np.ndarray] = []
        parents: list[np.ndarray] = []

        # Related cases share the same targets but sample their starts independently.
        rng = np.random.default_rng(settings.seed + case.identifier)
        case_goals = np.random.default_rng(
            settings.seed + case.family_identifier
        ).choice(goals, case.target_count, replace=False)
        # Teacher inputs remain background-only, independent of this candidate's feature choice.
        scorer = None
        if teacher is not None:
            teacher_features = GraphFeatureLookup(
                tables.raw,
                tables.lemma,
                tables.incoming,
                tables.outgoing,
                GraphFeatureSettings(
                    landmarks=settings.landmarks, filtered_local=False
                ),
            )
            scorer = VertexHeuristic(
                teacher, teacher_features, embeddings, case.constraints
            )

        # Compute exact remaining costs by traversing the case graph backward from this goal.
        for position, goal in enumerate(case_goals):
            costs_to_target = np.asarray(
                graph.distances(source=[int(goal)], mode="in")[0],
                dtype=np.float32,
            )
            sources, costs, cohort, partner, parent = sample_goal_rows(
                graph,
                int(goal),
                settings.rows_per_goal,
                rng,
                costs_to_target,
            )
            # Record real scored candidates, with exact labels from the same reverse BFS.
            if scorer is not None and position < settings.traced_targets_per_rule:
                observed: list[int] = []

                starts = np.flatnonzero(
                    np.isfinite(costs_to_target) & (costs_to_target >= 3)
                )
                start = (
                    int(rng.choice(starts))
                    if len(starts)
                    else int(rng.integers(len(words)))
                )
                asyncio.run(
                    search_case(
                        graph,
                        words,
                        word_ids,
                        start,
                        int(goal),
                        scorer,
                        budget=32,
                        mode=GameMode.REGULAR,
                        seconds=1,
                        observer=partial(collect_scored_words, observed, rng),
                        lookup_constraints=case.constraints,
                    )
                )
                if observed:
                    count = settings.rows_per_goal // 4
                    sources[:count] = rng.choice(observed, count)
                    costs[:count] = np.where(
                        np.isfinite(costs_to_target[sources[:count]]),
                        costs_to_target[sources[:count]],
                        -1,
                    )
                    cohort[:count] = SourceCohort.SEARCH_FRONTIER
            pair = np.column_stack((sources, np.full(len(sources), goal)))
            section = slice(
                position * settings.rows_per_goal,
                (position + 1) * settings.rows_per_goal,
            )
            base[section] = build_cost_features(
                np.nan_to_num(embeddings[sources], nan=0, posinf=0, neginf=0),
                np.nan_to_num(embeddings[pair[:, 1]], nan=0, posinf=0, neginf=0),
                case.constraints,
            ).numpy()

            # Write relation histograms into the rows belonging to this target.
            if relation_rows is not None and histograms is not None:
                values = histograms.values(pair.ravel(), case.constraints).reshape(
                    len(pair), 2, -1
                )
                relation_rows[section] = np.column_stack((values[:, 0], values[:, 1]))

            # Write witness bounds and availability flags for the same source/target pairs.
            if path_rows is not None and witnesses is not None:
                path_values = witnesses.values(
                    pair,
                    case.constraints,
                    min(COMPARISON_LANDMARKS, settings.landmarks),
                )
                available = path_values[:, -1] > 0
                if np.any(available & (costs < 0)) or np.any(
                    np.expm1(path_values[available, -2]) + 1e-4 < costs[available]
                ):
                    raise ValueError(
                        "A retained legal path contradicts the exact route label."
                    )
                path_rows[section] = path_values

            # The first columns describe the unrestricted graph. The rest count
            # links allowed by these rules. Save each part once for all comparisons.
            combined = tables.pairs(pair, case.constraints)
            background_width = full.shape[1]
            full[section] = combined[:, :background_width]
            local[section] = combined[:, background_width:]

            # Reuse the full background block when the smaller prefix already shares its storage.
            if small is not full:
                small[section] = prefix.pairs(pair, case.constraints)

            # Check canonical directed counts against the outgoing-label oracle.
            if (
                position == 0
                and case.constraints.edge_direction is EdgeDirection.OUTGOING
            ):
                vertices = pair.ravel().tolist()
                incoming: np.ndarray = np.asarray(
                    graph.degree(vertices, mode="in"), dtype=np.int64
                ).reshape(pair.shape)
                outgoing: np.ndarray = np.asarray(
                    graph.degree(vertices, mode="out"), dtype=np.int64
                ).reshape(pair.shape)
                counts = (
                    np.log1p(incoming),
                    np.log1p(outgoing),
                    incoming == 0,
                    outgoing == 0,
                )
                expected = np.column_stack(
                    [value[:, side] for side in (0, 1) for value in counts]
                )
                np.testing.assert_allclose(local[section], expected, atol=1e-6)

            # Partner row numbers start at zero for each goal. Move them to
            # the matching rows in this case before combining different goals.
            pairs.append(pair)
            labels.append(costs)
            kinds.append(cohort)
            partners.append(partner + position * settings.rows_per_goal)
            parents.append(parent)

        # Write every selected feature before publishing the completion marker.
        for array in (base, full, small, local, relation_rows, path_rows):
            if array is not None:
                array.flush()
        all_labels = np.concatenate(labels)
        torch.save(
            {
                "node_pairs": torch.from_numpy(np.concatenate(pairs)),
                "labels": torch.from_numpy(all_labels),
                "kinds": torch.from_numpy(np.concatenate(kinds)),
                "ranking_partner": torch.from_numpy(np.concatenate(partners)),
                "ranking_parent": torch.from_numpy(np.concatenate(parents)),
            },
            shard / "examples.pt",
        )
        report = {
            "case": case.identifier,
            "stage": case.stage,
            "seconds": time.monotonic() - started,
            "rows": rows,
            "edges": graph.ecount(),
            "reachable_fraction": float((all_labels >= 0).mean()),
        }
        (shard / "complete.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        del graph, base, full, small, local, array, relation_rows, path_rows


if __name__ == "__main__":
    generate(CliApp.run(RouteExampleSettings))
