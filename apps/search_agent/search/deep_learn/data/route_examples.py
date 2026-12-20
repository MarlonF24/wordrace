"""Generate exact route labels for named game profiles without PostgreSQL.

A reverse BFS from a target supplies distances from every source at once. Each
target contributes ordinary random sources, sources spread across distance bins,
and legal neighbours of sampled sources. These cohorts stay identifiable so a
deliberately difficult sample is never presented as ordinary gameplay prevalence.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from enum import IntEnum
from inspect import getfile
from pathlib import Path
from typing import TypedDict

import igraph as ig
import numpy as np
import polars as pl
import torch
from pydantic import Field, PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.data.sampled_pairs import MapCostDataset
from search_agent.search.deep_learn.features.graph import (
    LANDMARK_PAIR_WIDTH,
    LOCAL_PAIR_WIDTH,
    GraphFeatureIndex,
)
from search_agent.search.deep_learn.features.language import (
    COST_FEATURE_COUNT,
    build_cost_features,
)
from search_agent.search.igraph_search import GRAPH_EDGES_FILENAME, GRAPH_NODES_FILENAME
from search_agent.search.network_analysis import load_network
from search_agent.search.profiles import game_profiles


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
        profile_ids: Integer index into profiles for every row.
        profiles: Ordered names from game_profiles. These also name index files.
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


class ProfileDataSettings(BaseSettings):
    """Locate a snapshot and bound reproducible example generation.

    Attributes:
        graph_dir: Directory containing the exported node and edge Parquets.
        embeddings: NumPy matrix indexed by exported vertex ID. Unknown rows contain
            NaN. Inputs must be the archived vectors used by the recorded cache.
        output_dir: Fresh or matching resumable directory for tensors, indexes and
            manifests. Completed profiles are reused only with identical input hashes.
        goals: Number of distinct target words shared across every profile. Targets
            have an incoming link in the default definitions/base-form profile.
        rows_per_goal: Rows per target per profile. Must be divisible by eight. Half
            use uniform sources, a quarter distance groups, and a quarter next-word
            choices paired as one minimum-distance option and one other legal option.
        landmarks: Maximum landmarks per profile. Prefixes also supply eight-landmark
            controls. The largest strong component must contain this many vertices.
        seed: Seed for goals, sources, neighbours and reference-vertex selection.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    graph_dir: Path
    embeddings: Path
    output_dir: Path
    goals: PositiveInt = 1024
    rows_per_goal: int = Field(default=64, ge=8, multiple_of=8)
    landmarks: int = Field(default=32, ge=8)
    seed: int = 2027


def sample_goal_rows(
    graph: ig.Graph,
    goal: int,
    eligible: np.ndarray,
    valid_embedding: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label random sources, distance-balanced sources, and actual outgoing moves.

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
        neighbours = neighbours[valid_embedding[neighbours]]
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


def audit_embeddings(embeddings: np.ndarray, words: list[str]) -> dict[str, object]:
    """Count exact vector reuse and show examples without guessing its cause.

    Hashes locate repeated byte strings. Exact equality confirms each reported
    repeat. Word IDs remain distinct even if their language vectors are identical.
    """
    # Compare finite archived rows and retain a bounded set of readable examples.
    first: dict[bytes, int] = {}
    repeated = 0
    examples = []
    valid = np.isfinite(embeddings).all(axis=1)
    for node in np.flatnonzero(valid):
        digest = hashlib.sha256(embeddings[node].tobytes()).digest()
        previous = first.get(digest)
        if previous is not None and np.array_equal(
            embeddings[previous], embeddings[node]
        ):
            repeated += 1
            if len(examples) < 20:
                examples.append([words[previous], words[node]])
        else:
            first[digest] = int(node)
    norms = np.linalg.norm(embeddings[valid], axis=1)
    return {
        "finite_words": int(valid.sum()),
        "repeated_vector_rows": repeated,
        "unique_vectors": len(first),
        "zero_vectors": int((norms == 0).sum()),
        "norm_quantiles": np.quantile(norms, [0, 0.5, 1]).tolist(),
        "example_equal_vectors": examples,
        "encoder_provenance": "Unrecorded. The content of the embedding cache is identified by its hash.",
    }


def generate(settings: ProfileDataSettings) -> None:
    """Write resumable profile shards, then publish the combined training artifacts.

    The manifest fingerprints the graph and vector cache before any reuse. A
    completed profile owns a metadata shard, graph index and base/structure arrays.
    The final ready.json is written last. Training must not consume partial output.
    """
    # Reject source changes before accepting an existing profile or landmark cache.
    root = settings.output_dir
    root.mkdir(parents=True, exist_ok=True)
    inputs = {
        "settings": settings.model_dump(mode="json", exclude={"output_dir"}),
        "nodes_sha256": sha256_file(settings.graph_dir / GRAPH_NODES_FILENAME),
        "edges_sha256": sha256_file(settings.graph_dir / GRAPH_EDGES_FILENAME),
        "embeddings_sha256": sha256_file(settings.embeddings),
        "generator_sha256": sha256_file(Path(__file__)),
        "feature_code_sha256": sha256_file(Path(getfile(GraphFeatureIndex))),
    }
    manifest = root / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != inputs:
        raise ValueError(
            "This directory contains a different generation recipe or snapshot."
        )
    manifest.write_text(json.dumps(inputs, indent=2))
    if (root / "ready.json").exists():
        return
    nodes = pl.read_parquet(settings.graph_dir / GRAPH_NODES_FILENAME).sort("node_id")
    words = nodes["word"].to_list()
    embeddings = np.load(settings.embeddings, mmap_mode="r")
    if embeddings.shape[0] != len(nodes) or not np.array_equal(
        nodes["node_id"].to_numpy(), np.arange(len(nodes))
    ):
        raise ValueError("Embedding rows and contiguous graph IDs must match.")
    valid = (
        np.isfinite(embeddings).all(axis=1)
        & ~nodes["word"].str.contains(r"\s").to_numpy()
    )
    eligible = np.flatnonzero(valid)
    if not (root / "embedding_audit.json").exists():
        (root / "embedding_audit.json").write_text(
            json.dumps(audit_embeddings(embeddings, words), indent=2)
        )
    profiles = game_profiles()

    # Fix goals independently of labels and use the same targets across rule profiles.
    goals_path = root / "goals.npy"
    if not goals_path.exists():
        default = load_network(profiles["normal-glosses-lemma"], settings.graph_dir)
        candidates = eligible[np.asarray(default.degree(mode="in"))[eligible] > 0]
        np.save(
            goals_path,
            np.random.default_rng(settings.seed).choice(
                candidates, settings.goals, replace=False
            ),
        )
        del default
    goals = np.load(goals_path)
    per_profile = settings.goals * settings.rows_per_goal

    # Publish one independent shard per profile so interruption never loses earlier work.
    for profile_id, (name, constraints) in enumerate(profiles.items()):
        shard = root / name
        shard.mkdir(exist_ok=True)
        if (shard / "complete.json").exists():
            continue
        started = time.monotonic()
        graph = load_network(constraints, settings.graph_dir)
        index_path = shard / "index.npz"
        if index_path.exists():
            index = GraphFeatureIndex.load(index_path)
        else:
            index = GraphFeatureIndex.build(
                graph, settings.landmarks, settings.seed, "spread"
            )
            index.save(index_path)
        base = np.lib.format.open_memmap(
            shard / "base.npy",
            mode="w+",
            dtype=np.float32,
            shape=(per_profile, COST_FEATURE_COUNT),
        )
        structure = np.lib.format.open_memmap(
            shard / "structure.npy",
            mode="w+",
            dtype=np.float32,
            shape=(per_profile, len(index.schema())),
        )
        pairs, labels, kinds, partners, parent_ids = [], [], [], [], []
        rng = np.random.default_rng(settings.seed + profile_id)
        field_mask = np.asarray(
            [
                field in constraints.available_lexical_fields
                for field in SelectableLexicalKey
            ],
            dtype=np.float32,
        )
        pos_mask = np.asarray(
            [pos in constraints.available_pos for pos in WinkPosTag], dtype=np.float32
        )
        for goal_index, goal in enumerate(goals):
            sources, costs, cohort, partner, parent = sample_goal_rows(
                graph, int(goal), eligible, valid, settings.rows_per_goal, rng
            )
            pair = np.column_stack((sources, np.full(len(sources), goal)))
            start = goal_index * settings.rows_per_goal
            section = slice(start, start + settings.rows_per_goal)
            base[section] = build_cost_features(
                embeddings[sources],
                embeddings[pair[:, 1]],
                constraints.lemmatized,
                field_mask,
                pos_mask,
            ).numpy()
            structure[section] = index.pairs(pair)
            pairs.append(pair)
            labels.append(costs)
            kinds.append(cohort)
            partners.append(partner + start)
            parent_ids.append(parent)
            if (goal_index + 1) % 64 == 0:
                print(
                    f"{name}: {goal_index + 1}/{len(goals)} targets, {time.monotonic() - started:.1f}s",
                    flush=True,
                )
        base.flush()
        structure.flush()
        torch.save(
            {
                "node_pairs": torch.from_numpy(np.concatenate(pairs)),
                "labels": torch.from_numpy(np.concatenate(labels)),
                "kinds": torch.from_numpy(np.concatenate(kinds)),
                "ranking_partner": torch.from_numpy(np.concatenate(partners)),
                "ranking_parent": torch.from_numpy(np.concatenate(parent_ids)),
                "schema": index.schema(),
            },
            shard / "examples.pt",
        )
        (shard / "complete.json").write_text(
            json.dumps(
                {
                    "seconds": time.monotonic() - started,
                    "vertices": graph.vcount(),
                    "edges": graph.ecount(),
                    "rows": per_profile,
                    "landmarks": index.landmarks.tolist(),
                }
            )
        )
        del graph, index, base, structure
        gc.collect()

    # Assemble on disk rather than holding all profile feature matrices in RAM.
    rows = len(profiles) * per_profile
    base = np.lib.format.open_memmap(
        root / "base.partial.npy",
        mode="w+",
        dtype=np.float32,
        shape=(rows, COST_FEATURE_COUNT),
    )
    structure = np.lib.format.open_memmap(
        root / "structure.partial.npy",
        mode="w+",
        dtype=np.float32,
        shape=(rows, LOCAL_PAIR_WIDTH + 1 + LANDMARK_PAIR_WIDTH * settings.landmarks),
    )
    pairs, labels, kinds, partners, parent_ids = [], [], [], [], []
    for profile_id, name in enumerate(profiles):
        shard = root / name
        section = slice(profile_id * per_profile, (profile_id + 1) * per_profile)
        base[section] = np.load(shard / "base.npy", mmap_mode="r")
        structure[section] = np.load(shard / "structure.npy", mmap_mode="r")
        shard_metadata = torch.load(shard / "examples.pt", weights_only=True)
        pairs.append(shard_metadata["node_pairs"])
        labels.append(shard_metadata["labels"])
        kinds.append(shard_metadata["kinds"])
        partners.append(shard_metadata["ranking_partner"] + profile_id * per_profile)
        parent_ids.append(shard_metadata["ranking_parent"])
    MapCostDataset(torch.from_numpy(base), torch.cat(labels)).save(root / "dataset.pt")
    dataset_hash = sha256_file(root / "dataset.pt")
    metadata: ExampleMetadata = {
        "dataset_sha256": dataset_hash,
        "node_pairs": torch.cat(pairs),
        "profile_ids": torch.arange(len(profiles)).repeat_interleave(per_profile),
        "profiles": list(profiles),
        "kinds": torch.cat(kinds),
        "ranking_partner": torch.cat(partners),
        "ranking_parent": torch.cat(parent_ids),
    }
    torch.save(metadata, root / "examples.pt")
    schema = torch.load(root / next(iter(profiles)) / "examples.pt", weights_only=True)[
        "schema"
    ]
    torch.save(
        {
            "dataset_sha256": dataset_hash,
            "features": torch.from_numpy(structure),
            "schema": schema,
        },
        root / "structure_full.pt",
    )
    torch.save(
        {
            "dataset_sha256": dataset_hash,
            "features": torch.from_numpy(structure[:, :LOCAL_PAIR_WIDTH].copy()),
            "schema": schema[:LOCAL_PAIR_WIDTH],
        },
        root / "structure_local.pt",
    )

    # An eight-landmark prefix uses identical reference vertices to isolate count effects.
    control_landmark_count = 8
    small = np.empty(
        (rows, LOCAL_PAIR_WIDTH + 1 + LANDMARK_PAIR_WIDTH * control_landmark_count),
        dtype=np.float32,
    )
    control_schema: list[str] = []
    for profile_id, name in enumerate(profiles):
        section = slice(profile_id * per_profile, (profile_id + 1) * per_profile)
        index = GraphFeatureIndex.load(root / name / "index.npz")
        small[section] = index.pairs(
            metadata["node_pairs"][section].numpy(), control_landmark_count
        )
        control_schema = index.schema(control_landmark_count)
        del index
    torch.save(
        {
            "dataset_sha256": dataset_hash,
            "features": torch.from_numpy(small),
            "schema": control_schema,
        },
        root / "structure8.pt",
    )

    # A matched random-landmark control separates selection method from landmark count.
    random_features = np.lib.format.open_memmap(
        root / "random.partial.npy", mode="w+", dtype=np.float32, shape=structure.shape
    )
    for profile_id, (name, constraints) in enumerate(profiles.items()):
        section = slice(profile_id * per_profile, (profile_id + 1) * per_profile)
        index_path = root / name / "random_index.npz"
        if index_path.exists():
            index = GraphFeatureIndex.load(index_path)
        else:
            graph = load_network(constraints, settings.graph_dir)
            index = GraphFeatureIndex.build(
                graph, settings.landmarks, settings.seed, "random"
            )
            index.save(index_path)
            del graph
        random_features[section] = index.pairs(metadata["node_pairs"][section].numpy())
        del index
    torch.save(
        {
            "dataset_sha256": dataset_hash,
            "features": torch.from_numpy(random_features),
            "schema": schema,
        },
        root / "structure_random.pt",
    )
    del random_features
    (root / "random.partial.npy").unlink()
    audit = {
        "rows": rows,
        "profiles": list(profiles),
        "unique_sources": int(torch.unique(metadata["node_pairs"][:, 0]).numel()),
        "unique_targets": len(goals),
        "reachable_fraction": float((torch.cat(labels) >= 0).float().mean()),
        "cohorts": {
            SourceCohort.UNIFORM.value: "Uniformly sampled source. Each goal has an incoming link under the default profile.",
            SourceCohort.DISTANCE_STRATIFIED.value: "distance-stratified source",
            SourceCohort.NEXT_WORD_CHOICES.value: "paired choices from one parent: one minimum-distance and one other legal neighbour",
            SourceCohort.UNIFORM_FALLBACK.value: "uniform fallback for a parent without an eligible neighbour",
        },
        "scope": "Exact directed source-to-target distances under each profile, including collide POS restrictions. Collide meeting distances require a separate calculation.",
    }
    (root / "ready.json").write_text(json.dumps(audit, indent=2))
    del base, structure
    (root / "base.partial.npy").unlink()
    (root / "structure.partial.npy").unlink()


if __name__ == "__main__":
    generate(CliApp.run(ProfileDataSettings))
