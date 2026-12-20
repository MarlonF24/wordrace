"""Generate exact labels across varied masks while keeping serving features general.

Training rules, unseen validation rules and final-test rules are fixed before
labels are generated. Both word forms of a held-out mask stay outside training.
All rows use the same two unrestricted background graphs and tagged adjacency.
"""

from __future__ import annotations

import gc
import json
import time
from enum import IntEnum
from pathlib import Path
from typing import Literal, TypedDict

import igraph as ig
import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.data.sampled_pairs import MapCostDataset
from search_agent.search.deep_learn.features.graph import GraphFeatureIndex
from search_agent.search.deep_learn.features.language import (
    COST_FEATURE_COUNT,
    build_cost_features,
)
from search_agent.search.deep_learn.features.lookup import (
    GraphFeatureLookup,
    GraphFeatureSettings,
    prepare_tagged_edges,
)
from search_agent.search.network_analysis import load_network
from search_agent.search.profiles import ALL_POS, COLLIDE_AVAILABLE_POS, game_profiles


class SourceCohort(IntEnum):
    """Identify how an example's source word was chosen. Values are saved in kinds.

    UNIFORM samples source words directly. DISTANCE_STRATIFIED samples a distance
    before choosing a source at that distance. NEXT_WORD_CHOICES pairs two outgoing
    neighbours of one parent. UNIFORM_FALLBACK replaces a missing neighbour choice
    with an ordinary random source. Reports keep these populations separate.
    """

    UNIFORM = 0
    DISTANCE_STRATIFIED = 1
    NEXT_WORD_CHOICES = 2
    UNIFORM_FALLBACK = 3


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label random sources, distance-balanced sources, and actual outgoing moves.

    Args:
        graph: Directed graph containing the links permitted by this rule case.
        goal: Target vertex ID used by the reverse search.
        eligible: Vertex IDs permitted as sampled words.
        eligible_mask: Boolean array indexed by vertex ID, used to retain eligible
            outgoing neighbours when constructing legal-next-word comparisons.
        count: Number of rows to produce. Must be divisible by eight.
        rng: Generator controlling source and neighbour sampling.

    Returns source IDs, exact labels (-1 for unreachable), cohort codes, local
    partner-row indices, and parent vertex IDs. Random and distance-stratified
    sources exclude the target itself. A legal next move can reach the target.
    Source sampling is with replacement. Repeated rows remain visible.
    """
    # One reversed search labels every source, including all of their neighbours.
    distances = np.asarray(
        graph.distances(source=[goal], mode="in")[0], dtype=np.float32
    )
    pool = eligible[eligible != goal]
    random_count, balanced_count = count // 2, count // 4
    sources = rng.choice(pool, size=random_count).tolist()
    reachable = np.isfinite(distances[pool])
    observed = np.unique(distances[pool][reachable])

    # Spread the difficult cohort over observed distances without altering the random cohort.
    for _ in range(balanced_count):
        candidates = (
            pool[distances[pool] == rng.choice(observed)] if len(observed) else pool
        )
        sources.append(int(rng.choice(candidates)))
    kinds = [SourceCohort.UNIFORM] * random_count + [
        SourceCohort.DISTANCE_STRATIFIED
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
            best = int(neighbours[np.argmin(distances[neighbours])])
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
    labels = distances[source_ids]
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
        constraints: Complete allowed field/POS masks and word form.
        target_count: Number of shared goal IDs sampled for this case. Random
            training masks use fewer targets so more distinct masks fit the budget.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    identifier: int
    stage: Literal["training", "validation", "test"]
    constraints: EdgeConstraints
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


def rule_cases(settings: RouteDataSettings) -> list[RuleCase]:
    """Freeze standard, single-field and random families without using graph labels."""
    if settings.rules_path is not None:
        return [
            RuleCase.model_validate(case)
            for case in json.loads(settings.rules_path.read_text())
        ]

    # Group both forms together so a held-out field/POS mask cannot leak via its other form.
    families: list[tuple[str, EdgeConstraints, int]] = []
    seen: set[EdgeConstraints] = set()
    for rules in game_profiles().values():
        family = rules.model_copy(update={"lemmatized": False})
        if family not in seen:
            families.append(("training", family, settings.goals))
            seen.add(family)
    for index, field in enumerate(SelectableLexicalKey):
        family = EdgeConstraints(
            lemmatized=False,
            available_lexical_fields=frozenset({field}),
            available_pos=ALL_POS if index % 2 == 0 else COLLIDE_AVAILABLE_POS,
        )
        if family not in seen:
            families.append(("training", family, min(64, settings.goals)))
            seen.add(family)

    # Mix sparse/dense field choices and both familiar and new POS restrictions.
    rng = np.random.default_rng(settings.seed)
    fields, positions = list(SelectableLexicalKey), list(WinkPosTag)
    stages = (
        ["training"] * settings.mixed_training_families
        + ["validation"] * settings.heldout_families
        + ["test"] * settings.heldout_families
    )
    for stage in stages:
        while True:
            field_probability = rng.uniform(0.1, 0.9)
            pos_probability = rng.uniform(0.4, 1)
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
                        family,
                        min(32, settings.goals)
                        if stage == "training"
                        else settings.goals,
                    )
                )
                break
    return [
        RuleCase.model_validate(
            {
                "identifier": 2 * index + int(form),
                "stage": stage,
                "constraints": family.model_copy(update={"lemmatized": form}),
                "target_count": target_count,
            }
        )
        for index, (stage, family, target_count) in enumerate(families)
        for form in (False, True)
    ]


def prepare_tables(settings: RouteDataSettings, vertices: int) -> None:
    """Reuse verified unrestricted background arrays and build one tagged edge store."""
    tables = settings.output_dir / "tables"
    tables.mkdir(exist_ok=True)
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
    if not (tables / "tagged" / "complete.json").exists():
        started = time.monotonic()
        prepare_tagged_edges(
            settings.graph_dir / "wiktionary_edges.parquet", tables / "tagged", vertices
        )
        (tables / "tagged" / "complete.json").write_text(
            json.dumps({"seconds": time.monotonic() - started})
        )


def assemble(settings: RouteDataSettings, cases: list[RuleCase], stage: str) -> None:
    """Assemble row-aligned training/evaluation files and independent feature ablations."""
    directory = settings.output_dir / stage
    directory.mkdir(exist_ok=True)
    if (directory / "ready.json").exists():
        return
    selected = [case for case in cases if case.stage == stage]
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
    for count in sorted({min(8, settings.landmarks), settings.landmarks}):
        for local in (False, True):
            spec = GraphFeatureSettings(landmarks=count, filtered_local=local)
            provider = GraphFeatureLookup.load(settings.output_dir / "tables", spec)
            schema = provider.schema()
            matrix = np.lib.format.open_memmap(
                directory / f"features-{count}-{int(local)}.npy",
                mode="w+",
                dtype=np.float32,
                shape=(rows, len(schema)),
            )
            for position, case in enumerate(selected):
                shard = settings.output_dir / "shards" / str(case.identifier)
                section = slice(offsets[position], offsets[position + 1])
                background = np.load(shard / f"background-{count}.npy", mmap_mode="r")
                matrix[section, : background.shape[1]] = background
                if local:
                    matrix[section, background.shape[1] :] = np.load(
                        shard / "local.npy", mmap_mode="r"
                    )
            matrix.flush()
            torch.save(
                {
                    "dataset_sha256": digest,
                    "features": torch.from_numpy(matrix),
                    "schema": list(schema),
                    "feature_scope": "unrestricted_background_plus_rule_filtered_local",
                    "spec": spec.model_dump(),
                },
                directory / f"features-{count}-{int(local)}.pt",
            )
            del matrix, provider
            gc.collect()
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
        "nodes_sha256": sha256_file(settings.graph_dir / "wiktionary_nodes.parquet"),
        "edges_sha256": sha256_file(settings.graph_dir / "wiktionary_edges.parquet"),
        "embeddings_sha256": sha256_file(settings.embeddings),
        "generator_sha256": sha256_file(Path(__file__)),
        "features_sha256": sha256_file(
            Path(__file__).parents[1] / "features/lookup.py"
        ),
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
    nodes = pl.read_parquet(settings.graph_dir / "wiktionary_nodes.parquet").sort(
        "node_id"
    )
    if not np.array_equal(nodes["node_id"].to_numpy(), np.arange(len(nodes))):
        raise ValueError("Vertex IDs must be contiguous and zero based.")
    eligible = np.flatnonzero(~nodes["word"].str.contains(r"\s").to_numpy())
    valid = np.zeros(len(nodes), dtype=bool)
    valid[eligible] = True
    embeddings = np.load(settings.embeddings, mmap_mode="r")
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
    # Sample targets independently of candidate fitting and reuse them across rule cases.
    goals_path = root / "goals.npy"
    if not goals_path.exists():
        graph = load_network(
            game_profiles()["normal-glosses-lemma"], settings.graph_dir
        )
        candidates = eligible[np.asarray(graph.degree(mode="in"))[eligible] > 0]
        if settings.exclude_goals is not None:
            candidates = candidates[
                ~np.isin(candidates, np.load(settings.exclude_goals))
            ]
        np.save(
            goals_path,
            np.random.default_rng(settings.seed).choice(
                candidates, settings.goals, replace=False
            ),
        )
        del graph
    goals = np.load(goals_path)

    # Only labels use filtered graphs. Model inputs never use filtered components
    # or configuration-specific reference distances.
    for case in cases:
        shard = root / "shards" / str(case.identifier)
        shard.mkdir(parents=True, exist_ok=True)
        if (shard / "complete.json").exists():
            continue
        started = time.monotonic()
        graph = load_network(case.constraints, settings.graph_dir)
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
        local = np.lib.format.open_memmap(
            shard / "local.npy", mode="w+", dtype=np.float32, shape=(rows, 8)
        )
        pairs, labels, kinds, partners, parents = [], [], [], [], []
        field_mask = np.asarray(
            [
                field in case.constraints.available_lexical_fields
                for field in SelectableLexicalKey
            ],
            dtype=np.float32,
        )
        pos_mask = np.asarray(
            [pos in case.constraints.available_pos for pos in WinkPosTag],
            dtype=np.float32,
        )
        rng = np.random.default_rng(settings.seed + case.identifier)
        case_goals = np.random.default_rng(settings.seed + case.identifier // 2).choice(
            goals, case.target_count, replace=False
        )
        for position, goal in enumerate(case_goals):
            sources, costs, cohort, partner, parent = sample_goal_rows(
                graph, int(goal), eligible, valid, settings.rows_per_goal, rng
            )
            pair = np.column_stack((sources, np.full(len(sources), goal)))
            section = slice(
                position * settings.rows_per_goal,
                (position + 1) * settings.rows_per_goal,
            )
            base[section] = build_cost_features(
                np.nan_to_num(embeddings[sources], nan=0, posinf=0, neginf=0),
                np.nan_to_num(embeddings[pair[:, 1]], nan=0, posinf=0, neginf=0),
                case.constraints.lemmatized,
                field_mask,
                pos_mask,
            ).numpy()
            combined = tables.pairs(pair, case.constraints)
            full[section] = combined[:, :-8]
            local[section] = combined[:, -8:]
            if small is not full:
                small[section] = prefix.pairs(pair, case.constraints)

            # Confirm serving's filtered counts against the actual graph used for labels.
            if position == 0:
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
        del graph, base, full, small, local, array
        gc.collect()
    # Assemble aligned base/graph files separately for each rule-family partition.
    for stage in ("training", "validation", "test"):
        assemble(settings, cases, stage)
    (root / "ready.json").write_text(
        json.dumps({"cases": len(cases), "goals": len(goals)})
    )


if __name__ == "__main__":
    generate(CliApp.run(RouteDataSettings))
