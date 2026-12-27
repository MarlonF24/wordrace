"""Generate exact labels across varied masks while keeping serving features general.

Training rules, unseen validation rules and final-test rules are fixed before
labels are generated. Both word forms and every traversal direction of a held-out mask stay outside
training.
All rows use the same two unrestricted background graphs and tagged adjacency.
Labels are minimum path costs. This generator currently assigns each move cost 1
and obtains those labels through unweighted reverse breadth-first search.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import shutil
import time
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import Literal, TypedDict

import igraph as ig
import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.storage import (
    MapCostDataset,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.engine import (
    VertexHeuristic,
    search_case,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.assembly import (
    build_cost_features,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.index import (
    GraphFeatureIndex,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    GraphFeatureLookup,
    GraphFeatureSettings,
    RelationHistograms,
    prepare_relation_histograms,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.paths import (
    PathWitnesses,
    prepare_path_witnesses,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
)
from search_agent.search.graph.adjacency import (
    TAGGED_LAYOUT_FILENAME,
    prepare_tagged_edges,
)
from search_agent.search.graph.artifacts import GraphIdentity
from search_agent.search.network_analysis.network_analysis import load_network
from search_agent.search.profiles import (
    ALL_LEXICAL_FIELDS,
    ALL_POS,
    COLLIDE_AVAILABLE_POS,
    GLOSSES_ONLY,
    game_profiles,
)


class SourceCohort(IntEnum):
    """Identify how an example's source word was chosen. Values are saved in kinds.

    UNIFORM samples source words directly. COST_STRATIFIED samples a cost
    before choosing a source at that cost. NEXT_WORD_CHOICES pairs two outgoing
    neighbours of one parent. UNIFORM_FALLBACK replaces a missing neighbour choice
    with an ordinary random source. SEARCH_FRONTIER samples words scored during
    an actual teacher-guided search. Reports keep these populations separate.
    """

    UNIFORM = 0
    COST_STRATIFIED = 1
    NEXT_WORD_CHOICES = 2
    UNIFORM_FALLBACK = 3
    SEARCH_FRONTIER = 4


def collect_scored_words(
    observed: list[int], rng: np.random.Generator, vertices: np.ndarray
) -> None:
    """Append up to 256 sampled candidate IDs per scoring batch, bounded to 8192 IDs.

    The caller owns the list and random generator for one target's search.
    Sampling across batches retains later search decisions within a fixed budget.
    """

    # Bound the collected search observations so one target cannot dominate memory.
    if len(observed) < 8192:
        observed.extend(
            rng.choice(
                vertices, min(256, len(vertices), 8192 - len(observed)), replace=False
            ).tolist()
        )


class ExampleMetadata(TypedDict):
    """Describe rows without trying to recover word identities from their vectors.

    Attributes:
        dataset_sha256: Content hash of the matching base feature/label file.
        node_pairs: Integer tensor (rows, 2), with exported source ID then target ID.
        profile_ids: Rule-case ID for each row, matching `RuleCase.identifier`.
        profiles: String rule-case IDs in `RuleCase.identifier` order. The stored
            field name is shared with existing datasets. It does not limit serving rules.
        kinds: SourceCohort code describing how each row's source word was chosen.
        ranking_partner: Row index of the other next-word choice from the same
            parent, goal and rules. A row points to itself without a comparison.
        ranking_parent: Exported vertex ID of that shared parent, or -1 without
            a recorded comparison. Both candidate words are its outgoing neighbours.
    """

    dataset_sha256: str
    node_pairs: torch.Tensor
    profile_ids: torch.Tensor
    profiles: list[str]
    kinds: torch.Tensor
    ranking_partner: torch.Tensor
    ranking_parent: torch.Tensor


def sample_goal_rows(
    graph: ig.Graph,
    goal: int,
    eligible: np.ndarray,
    eligible_mask: np.ndarray,
    count: int,
    rng: np.random.Generator,
    costs_to_target: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label random sources, cost-balanced sources, and actual outgoing moves.

    Args:
        graph: Directed graph containing the links permitted by this rule case.
        goal: Target vertex ID used by the reverse search.
        eligible: Vertex IDs permitted as sampled words.
        eligible_mask: Boolean array indexed by vertex ID, used to retain eligible
            outgoing neighbours when constructing legal-next-word comparisons.
        count: Number of rows to produce. Must be divisible by eight.
        rng: Generator controlling source and neighbour sampling.

    Returns source IDs, exact labels (-1 for unreachable), cohort codes, local
    partner-row indices, and parent vertex IDs. Random and cost-stratified
    sources exclude the target itself. A legal next move can reach the target.
    Source sampling is with replacement. Repeated rows remain visible.
    """
    # One reversed search labels every source, including all of their neighbours.
    if costs_to_target is None:
        costs_to_target = np.asarray(
            graph.distances(source=[goal], mode="in")[0], dtype=np.float32
        )
    pool = eligible[eligible != goal]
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
        neighbours = neighbours[eligible_mask[neighbours]]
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
    """Record one complete mask and the role of its labels in model development.

    Attributes:
        identifier: Stable numeric case ID used in row metadata and file names.
        stage: Training includes known-rule target partitions. Validation/test cases
            contain rule families absent from training and from each other.
        family_identifier: Field/POS family shared across forms and directions.
        cohort: Explicit source of the family, used for evaluation selection.
        constraints: Complete allowed field/POS masks, word form and traversal direction.
        target_count: Number of shared goal IDs sampled for this case. Random
            training masks use fewer targets so more distinct masks fit the budget.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    identifier: NonNegativeInt
    family_identifier: NonNegativeInt
    cohort: Literal["standard", "single_field", "single_pos", "mixed", "empty"]
    stage: Literal["training", "validation", "test"]
    constraints: LinkLookupConstraints
    target_count: int = Field(ge=3)


class RouteDataSettings(BaseSettings):
    """Locate archived inputs and choose the size of one reproducible experiment round.

    Attributes:
        graph_dir: Corrected node/edge Parquets used for exact route labels.
        embeddings: Vertex-aligned language vectors used by the language controls.
        background_dir: Existing normal-all-raw/lemma directories with index.npz.
        output_dir: New or interrupted directory containing frozen inputs and shards.
        goals: Distinct goals shared across rule cases, split by target during fitting.
        rows_per_goal: Number of examples per goal/case, divisible by eight.
        landmarks: Reference count available in the shared background indices.
        mixed_training_families: Additional multi-field masks alongside standard and single-field cases.
        heldout_families: New mask families for each of validation and final test.
        rules_path: Optional frozen RuleCase list for a final fresh-target assessment.
        exclude_goals: Optional saved goal IDs excluded when sampling fresh targets.
        seed: Seed for frozen masks, goals and row sampling.
        shared_tables: Read-only existing background/tagged arrays copied without recomputing graph measurements.
        include_path_witnesses: Add bounded, labeled reference paths that can be
            checked against arbitrary request masks. See features.graph.paths.PathWitnesses.
        include_relation_histograms: Prepare projected relation-count feature comparisons.
        teacher_model: Frozen previous graph-only model for collecting search examples.
        traced_targets_per_rule: Targets whose first quarter of random rows is replaced
            by candidates considered during an actual teacher-guided search.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    graph_dir: Path
    embeddings: Path
    background_dir: Path
    output_dir: Path
    goals: int = Field(default=128, ge=3)
    rows_per_goal: int = Field(default=64, ge=8, multiple_of=8)
    landmarks: int = Field(default=32, ge=1)
    mixed_training_families: int = Field(default=32, ge=0)
    heldout_families: int = Field(default=8, ge=1)
    rules_path: Path | None = None
    exclude_goals: Path | None = None
    seed: int = 3127
    shared_tables: Path | None = None
    include_relation_histograms: bool = False
    include_path_witnesses: bool = False
    teacher_model: Path | None = None
    traced_targets_per_rule: int = Field(default=0, ge=0)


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


def rule_cases(settings: RouteDataSettings) -> list[RuleCase]:
    """Freeze standard, single-field and random families without using graph labels."""

    # Honor an explicitly frozen case list before generating additional rule families.
    if settings.rules_path is not None:
        return validate_rule_cases(
            [
                RuleCase.model_validate(case)
                for case in json.loads(settings.rules_path.read_text())
            ]
        )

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
    cases = []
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


def prepare_tables(settings: RouteDataSettings, vertices: int) -> None:
    """Reuse verified unrestricted background arrays and build one tagged edge store."""
    tables = settings.output_dir / "tables"
    tables.mkdir(exist_ok=True)
    # Reuse immutable arrays while keeping new relation files in this round's directory.
    if settings.shared_tables is not None:
        origin = json.loads((settings.shared_tables.parent / "inputs.json").read_text())
        for name, filename in (
            ("nodes_sha256", "nodes.parquet"),
            ("edges_sha256", "edges.parquet"),
        ):
            if origin[name] != sha256_file(settings.graph_dir / filename):
                raise ValueError("Shared tables describe a different dictionary graph.")
        shutil.copytree(settings.shared_tables, tables, dirs_exist_ok=True)

    # Reuse copied backgrounds or load the two unrestricted word-form indices.
    for name in ("raw", "lemma"):
        target = tables / f"{name}.npz"
        if not target.exists():
            index = GraphFeatureIndex.load(
                settings.background_dir / f"normal-all-{name}" / "index.npz"
            )
            if len(index.local) != vertices:
                raise ValueError(
                    "Background arrays differ from the exported vertex mapping."
                )
            index.save(target)

    # The adjacency writer publishes its layout only after both directions are complete.
    if not (tables / "tagged" / TAGGED_LAYOUT_FILENAME).exists():
        prepare_tagged_edges(
            settings.graph_dir / "edges.parquet",
            tables / "tagged",
            GraphIdentity.read(settings.graph_dir),
        )

    # Prepare optional relation counts only when the selected feature comparisons need them.
    if settings.include_relation_histograms:
        prepare_relation_histograms(tables, vertices)

    # Prepare rule-checkable reference paths for the requested witness comparisons.
    if settings.include_path_witnesses:
        prepare_path_witnesses(settings.graph_dir, tables, min(8, settings.landmarks))


def feature_variants(settings: RouteDataSettings) -> list[GraphFeatureSettings]:
    """Define matched feature files without constructing unused combinations."""
    result = [
        GraphFeatureSettings(landmarks=count, filtered_local=local)
        for count in sorted({min(8, settings.landmarks), settings.landmarks})
        for local in (False, True)
    ]
    if settings.include_relation_histograms:
        result.extend(
            GraphFeatureSettings(
                landmarks=count, filtered_local=False, relation_histograms=True
            )
            for count in sorted({min(8, settings.landmarks), settings.landmarks})
        )
    if settings.include_path_witnesses:
        result.extend(
            GraphFeatureSettings(
                landmarks=count, filtered_local=False, witness_references=min(8, count)
            )
            for count in sorted({min(8, settings.landmarks), settings.landmarks})
        )
        if settings.include_relation_histograms:
            result.append(
                GraphFeatureSettings(
                    landmarks=settings.landmarks,
                    filtered_local=False,
                    relation_histograms=True,
                    witness_references=min(8, settings.landmarks),
                )
            )
    return result


def assemble(settings: RouteDataSettings, cases: list[RuleCase], stage: str) -> None:
    """Assemble row-aligned training/evaluation files and independent feature ablations."""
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
    labels, pairs, kinds, partners, parents, profiles = [], [], [], [], [], []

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
        provider = GraphFeatureLookup.load(
            settings.output_dir / "tables", feature_settings
        )
        schema = provider.schema()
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
        del matrix, provider
        path.with_suffix(".npy").unlink()
    (directory / "ready.json").write_text(
        json.dumps({"rows": rows, "dataset_sha256": digest})
    )


def generate(settings: RouteDataSettings) -> None:
    """Prepare shared tables, exact labels and frozen unseen-rule datasets, resuming shards."""
    root = settings.output_dir
    root.mkdir(parents=True, exist_ok=True)
    # Freeze sampled rules and fingerprints before creating any reusable data files.
    cases = rule_cases(settings)
    recipe = {
        "settings": settings.model_dump(mode="json"),
        "cases": [case.model_dump(mode="json") for case in cases],
        "nodes_sha256": sha256_file(settings.graph_dir / "nodes.parquet"),
        "edges_sha256": sha256_file(settings.graph_dir / "edges.parquet"),
        "embeddings_sha256": sha256_file(settings.embeddings),
        "generator_sha256": sha256_file(Path(__file__)),
        "features_sha256": sha256_file(Path(inspect.getfile(GraphFeatureLookup))),
    }
    # Archived background tables must describe the same graph as the new exact labels.
    provenance_path = settings.background_dir / "cached-index-provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if any(
            provenance[key] != recipe[key] for key in ("nodes_sha256", "edges_sha256")
        ):
            raise ValueError(
                "Background indices were built from a different graph snapshot."
            )
    manifest = root / "inputs.json"

    # Require an interrupted generation to retain its original settings and case identities.
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        # Masks are sets. Their order in JSON can change between Python processes.
        previous_settings = RouteDataSettings.model_validate(previous.pop("settings"))
        previous_cases = [
            RuleCase.model_validate(case) for case in previous.pop("cases")
        ]
        fingerprints = {
            key: value
            for key, value in recipe.items()
            if key not in {"settings", "cases"}
        }
        if (
            previous_settings != settings
            or previous_cases != cases
            or previous != fingerprints
        ):
            raise ValueError(
                "Existing data has different source files or generation settings."
            )
    manifest.write_text(json.dumps(recipe, indent=2))
    # Align vertex IDs, eligible words and language-vector rows across every case.
    nodes = pl.read_parquet(settings.graph_dir / "nodes.parquet").sort("node_id")
    if not np.array_equal(nodes["node_id"].to_numpy(), np.arange(len(nodes))):
        raise ValueError("Vertex IDs must be contiguous and zero based.")
    eligible = np.arange(len(nodes))
    valid = np.zeros(len(nodes), dtype=bool)
    valid[eligible] = True
    embeddings = np.load(settings.embeddings, mmap_mode="r")
    words = nodes["word"].to_list()
    word_ids = (
        {word: index for index, word in enumerate(words)}
        if settings.teacher_model
        else {}
    )
    # Prepare the shared background indices and compact relation store once.
    prepare_tables(settings, len(nodes))
    tables = GraphFeatureLookup.load(
        root / "tables", GraphFeatureSettings(landmarks=settings.landmarks)
    )
    prefix = GraphFeatureLookup(
        tables.raw,
        tables.lemma,
        tables.incoming,
        tables.outgoing,
        GraphFeatureSettings(
            landmarks=min(8, settings.landmarks), filtered_local=False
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
        from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
            load_inference,
        )

        teacher = load_inference(
            settings.teacher_model,
            torch.device("cpu"),
            expected_graph_columns=tuple(
                "background_" + name for name in tables.raw.schema(settings.landmarks)
            ),
        )
    # Sample targets independently of candidate fitting and reuse them across rule cases.
    goals_path = root / "goals.npy"
    if not goals_path.exists():
        # Share targets across rule families, keeping a bounded share of isolated words.
        incoming = np.maximum(tables.raw.local[:, 0], tables.lemma.local[:, 0])
        candidates = eligible[incoming[eligible] > 0]
        if settings.exclude_goals is not None:
            candidates = candidates[
                ~np.isin(candidates, np.load(settings.exclude_goals))
            ]
        rng = np.random.default_rng(settings.seed)
        pool = (
            eligible
            if settings.exclude_goals is None
            else eligible[~np.isin(eligible, np.load(settings.exclude_goals))]
        )
        count = min(len(candidates), settings.goals - max(1, settings.goals // 10))
        chosen = rng.choice(candidates, count, replace=False)
        remainder = rng.choice(
            np.setdiff1d(pool, chosen), settings.goals - count, replace=False
        )
        selected_goals = np.concatenate((chosen, remainder))
        np.save(goals_path, selected_goals)
    goals = np.load(goals_path)

    # Only labels use filtered graphs. Model inputs never use filtered components
    # or configuration-specific reference costs.
    for case in cases:
        shard = root / "shards" / str(case.identifier)
        shard.mkdir(parents=True, exist_ok=True)

        # Resume after completed shards while leaving their labels and target identities intact.
        if (shard / "complete.json").exists():
            continue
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
                shard / f"background-{min(8, settings.landmarks)}.npy",
                mode="w+",
                dtype=np.float32,
                shape=(rows, len(prefix.schema())),
            )
            if settings.landmarks > 8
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
                shape=(rows, len(PathWitnesses.names(min(8, settings.landmarks)))),
            )
            if witnesses
            else None
        )
        local = np.lib.format.open_memmap(
            shard / "local.npy", mode="w+", dtype=np.float32, shape=(rows, 8)
        )
        pairs, labels, kinds, partners, parents = [], [], [], [], []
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
                eligible,
                valid,
                settings.rows_per_goal,
                rng,
                costs_to_target,
            )
            # Record real scored candidates, with exact labels from the same reverse BFS.
            if scorer is not None and position < settings.traced_targets_per_rule:
                observed: list[int] = []

                starts = eligible[
                    np.isfinite(costs_to_target[eligible])
                    & (costs_to_target[eligible] >= 3)
                ]
                start = int(rng.choice(starts if len(starts) else eligible))
                asyncio.run(
                    search_case(
                        graph,
                        words,
                        word_ids,
                        start,
                        int(goal),
                        scorer,
                        32,
                        "regular",
                        1,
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
                    pair, case.constraints, min(8, settings.landmarks)
                )
                available = path_values[:, -1] > 0
                if np.any(available & (costs < 0)) or np.any(
                    np.expm1(path_values[available, -2]) + 1e-4 < costs[available]
                ):
                    raise ValueError(
                        "A retained legal path contradicts the exact route label."
                    )
                path_rows[section] = path_values
            combined = tables.pairs(pair, case.constraints)
            full[section] = combined[:, :-8]
            local[section] = combined[:, -8:]

            # Reuse the full background block when the smaller prefix already shares its storage.
            if small is not full:
                small[section] = prefix.pairs(pair, case.constraints)

            # Check canonical directed counts against the outgoing-label oracle.
            if (
                position == 0
                and case.constraints.edge_direction is EdgeDirection.OUTGOING
            ):
                expected = np.column_stack(
                    [
                        value[:, side]
                        for side in (0, 1)
                        for value in (
                            np.log1p(
                                np.asarray(
                                    graph.degree(pair.ravel().tolist(), mode="in")
                                )
                            ).reshape(pair.shape),
                            np.log1p(
                                np.asarray(
                                    graph.degree(pair.ravel().tolist(), mode="out")
                                )
                            ).reshape(pair.shape),
                            np.asarray(
                                graph.degree(pair.ravel().tolist(), mode="in")
                            ).reshape(pair.shape)
                            == 0,
                            np.asarray(
                                graph.degree(pair.ravel().tolist(), mode="out")
                            ).reshape(pair.shape)
                            == 0,
                        )
                    ]
                )
                np.testing.assert_allclose(local[section], expected, atol=1e-6)
            pairs.append(pair)
            labels.append(costs)
            kinds.append(cohort)
            partners.append(partner + position * settings.rows_per_goal)
            parents.append(parent)

        # Flush optional witness rows before publishing the shard completion record.
        if path_rows is not None:
            path_rows.flush()

        # Flush optional relation rows before publishing the shard completion record.
        if relation_rows is not None:
            relation_rows.flush()

        # Flush every feature matrix before saving labels and declaring this shard complete.
        for array in (base, full, small, local):
            array.flush()
        torch.save(
            {
                "node_pairs": torch.from_numpy(np.concatenate(pairs)),
                "labels": torch.from_numpy(np.concatenate(labels)),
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
            "reachable_fraction": float((np.concatenate(labels) >= 0).mean()),
        }
        (shard / "complete.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        del graph, base, full, small, local, array, relation_rows, path_rows
    # Assemble aligned base/graph files separately for each rule-family partition.
    for stage in ("training", "validation", "test"):
        assemble(settings, cases, stage)
    (root / "ready.json").write_text(
        json.dumps({"cases": len(cases), "goals": len(goals)})
    )


if __name__ == "__main__":
    generate(CliApp.run(RouteDataSettings))
