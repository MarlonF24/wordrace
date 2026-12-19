"""Attach directed graph statistics to a saved tensor dataset by exact vector matches.

The archive is read as PostgreSQL COPY text without a running database. Missing
or ambiguous vector-to-word matches remain explicitly missing, never guessed.
Statistics use complete raw/lemma graphs and are auxiliary approximations for
rows with narrower field/POS constraints. No labels or test statistics are used
for feature construction; known graph structure is a transductive input.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import igraph as ig
import numpy as np
import polars as pl
import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.db import EMBEDDING_DIMENSION
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.cost_model import COST_FEATURE_SLICES
from search_agent.search.deep_learn.training import sha256_file
from search_agent.search.igraph_search import (
    GRAPH_DATA_DIR,
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
)
from search_agent.search.network_analysis import load_network


class PreparationSettings(BaseSettings):
    """Specify immutable dataset/archive inputs and a local feature-cache directory."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    dataset: Path
    embeddings_dump: Path
    output_dir: Path
    graph_dir: Path = GRAPH_DATA_DIR
    landmarks: PositiveInt = 8
    seed: int = 42


def export_embeddings(dump: Path, nodes: pl.DataFrame, destination: Path) -> np.ndarray:
    """Write archive vectors by graph vertex ID, preserving absent entries as NaN.

    Existing cache files are reused only inside the same fingerprinted output
    directory. COPY-escaped words that do not match a graph name stay absent.
    Vector text is parsed directly to float32, matching pgvector's storage.
    """
    if destination.exists():
        return np.load(destination, mmap_mode="r")
    mapping = dict(zip(nodes["word"].to_list(), nodes["node_id"].to_list()))
    partial = destination.with_suffix(".partial.npy")
    matrix = np.lib.format.open_memmap(
        partial,
        mode="w+",
        dtype=np.float32,
        shape=(len(nodes), EMBEDDING_DIMENSION),
    )
    matrix[:] = np.nan
    process = subprocess.Popen(
        ["pg_restore", "--data-only", "--table=embeddings", "--file=-", str(dump)],
        stdout=subprocess.PIPE,
        text=True,
    )
    if process.stdout is None:
        raise RuntimeError("Archive stream could not be opened.")
    copying = False
    matched = 0
    for line in process.stdout:
        if line.startswith("COPY ml.embeddings "):
            if "(word, graph_id, embedding)" not in line:
                raise ValueError("Unexpected embeddings COPY schema.")
            copying = True
            continue
        if not copying:
            continue
        if line.rstrip() == r"\.":
            copying = False
            continue
        word, _, vector = line.rstrip("\n").split("\t")
        node_id = mapping.get(word)
        if node_id is None:
            continue
        values = np.fromstring(vector.strip("[]"), sep=",", dtype=np.float32)
        if values.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(values).all():
            raise ValueError("Invalid archive embedding.")
        matrix[node_id] = values
        matched += 1
        if matched % 100_000 == 0:
            print("Loaded archive vectors:", matched, flush=True)
    if process.wait() != 0:
        raise RuntimeError("pg_restore failed while reading embeddings.")
    matrix.flush()
    partial.replace(destination)
    print("Archive vertices matched:", matched, flush=True)
    return matrix


def match_endpoint_ids(
    features: torch.Tensor, embeddings: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    """Find exact, unique archive identities for both stored endpoint vectors.

    Digests index candidates; a byte comparison confirms every match. Identical
    archive vectors shared by several words are ambiguous and receive ID -1.
    """
    hashes = np.empty((len(features), 2), dtype="V32")
    representatives: dict[bytes, tuple[int, int]] = {}
    columns = (
        COST_FEATURE_SLICES["current_embedding"],
        COST_FEATURE_SLICES["target_embedding"],
    )
    for side, selection in enumerate(columns):
        for row, vector in enumerate(features[:, selection].numpy()):
            digest = hashlib.sha256(vector.tobytes()).digest()
            hashes[row, side] = digest
            representatives.setdefault(digest, (row, side))
    print("Unique endpoint vectors:", len(representatives), flush=True)
    matches: dict[bytes, list[int]] = {}
    for node_id, vector in enumerate(embeddings):
        if not np.isfinite(vector[0]):
            continue
        digest = hashlib.sha256(vector.tobytes()).digest()
        original = representatives.get(digest)
        if original is not None:
            row, side = original
            if vector.tobytes() != features[row, columns[side]].numpy().tobytes():
                raise ValueError("Vector digest collision detected.")
            matches.setdefault(digest, []).append(node_id)
    ids = np.full(hashes.shape, -1, dtype=np.int64)
    for side in range(2):
        ids[:, side] = [
            matches[digest.tobytes()][0]
            if len(matches.get(digest.tobytes(), [])) == 1
            else -1
            for digest in hashes[:, side]
        ]
    report = {
        "endpoint_occurrences": int(ids.size),
        "matched_unique_occurrences": int(np.count_nonzero(ids >= 0)),
        "unmatched_vector_types": len(representatives.keys() - matches.keys()),
        "ambiguous_vector_types": sum(len(values) > 1 for values in matches.values()),
    }
    return ids, report


def pair_structural_features(
    graph: ig.Graph, node_pairs: np.ndarray, landmark_count: int, seed: int
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[int]]:
    """Compute full-graph endpoint statistics and directed landmark geometry.

    The landmark lower bound uses finite directed distance differences before
    log transformation. Missing endpoints yield zero features and explicit flags.
    Component numeric identifiers are used only for equality, not as distances.
    """
    incoming, outgoing = (
        np.asarray(graph.degree(mode="in")),
        np.asarray(graph.degree(mode="out")),
    )
    components = graph.connected_components(mode="strong")
    membership = np.asarray(components.membership)
    sizes = np.asarray(components.sizes())
    node_local = np.column_stack(
        (
            np.log1p(incoming),
            np.log1p(outgoing),
            np.log1p(sizes[membership]),
            outgoing == 0,
            incoming == 0,
        )
    ).astype(np.float32)
    local_names = [
        f"{side}_{name}"
        for side in ("source", "target")
        for name in (
            "log_in_degree",
            "log_out_degree",
            "log_scc_size",
            "no_successors",
            "no_predecessors",
            "missing_identity",
        )
    ] + ["same_strong_component"]
    local_blocks = []
    for side in range(2):
        missing = node_pairs[:, side] < 0
        block = node_local[node_pairs[:, side].clip(0)].copy()
        block[missing] = 0
        local_blocks.append(np.column_stack((block, missing)))
    same_component = (
        membership[node_pairs[:, 0].clip(0)] == membership[node_pairs[:, 1].clip(0)]
    ) & (node_pairs >= 0).all(axis=1)
    local = np.column_stack((*local_blocks, same_component)).astype(np.float32)

    # Seeded landmarks are selected from the largest mutually reachable region.
    core = components[int(np.argmax(sizes))]
    landmarks = (
        np.random.default_rng(seed)
        .choice(core, size=landmark_count, replace=False)
        .tolist()
    )
    forward = np.asarray(
        graph.distances(source=landmarks, mode="out"), dtype=np.float32
    ).T
    reverse = np.asarray(
        graph.distances(source=landmarks, mode="in"), dtype=np.float32
    ).T
    geometry = np.column_stack((forward, reverse))
    finite = np.isfinite(geometry)
    transformed = np.column_stack(
        (np.log1p(np.where(finite, geometry, 0)), finite)
    ).astype(np.float32)
    landmark_blocks = []
    for side in range(2):
        block = transformed[node_pairs[:, side].clip(0)].copy()
        block[node_pairs[:, side] < 0] = 0
        landmark_blocks.append(block)
    source_geometry, target_geometry = (
        geometry[node_pairs[:, side].clip(0)] for side in range(2)
    )
    valid = (
        np.isfinite(source_geometry)
        & np.isfinite(target_geometry)
        & np.all(node_pairs >= 0, axis=1, keepdims=True)
    )
    differences = np.zeros_like(source_geometry)
    np.subtract(target_geometry, source_geometry, out=differences, where=valid)
    differences[:, landmark_count:] *= -1
    bound = np.log1p(differences.max(axis=1).clip(0))
    landmark_names = [
        f"{side}_{direction}_{index}_{kind}"
        for side in ("source", "target")
        for kind in ("log_distance", "reachable")
        for direction in ("from_landmark", "to_landmark")
        for index in range(landmark_count)
    ] + ["log_landmark_lower_bound"]
    geometry_features = np.column_stack((*landmark_blocks, bound)).astype(np.float32)
    return local, geometry_features, local_names, landmark_names, landmarks


def prepare(settings: PreparationSettings) -> None:
    """Build fingerprinted, row-aligned sidecars without rewriting language features."""
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {
        "dataset": sha256_file(settings.dataset),
        "embeddings_dump": sha256_file(settings.embeddings_dump),
        "nodes": sha256_file(settings.graph_dir / GRAPH_NODES_FILENAME),
        "edges": sha256_file(settings.graph_dir / GRAPH_EDGES_FILENAME),
    }
    identity = settings.output_dir / "inputs.json"
    if identity.exists() and json.loads(identity.read_text()) != inputs:
        raise ValueError("The feature-cache directory belongs to different inputs.")
    identity.write_text(json.dumps(inputs, indent=2))
    nodes = pl.read_parquet(settings.graph_dir / GRAPH_NODES_FILENAME).sort("node_id")
    embeddings = export_embeddings(
        settings.embeddings_dump, nodes, settings.output_dir / "vertex_embeddings.npy"
    )
    data = torch.load(settings.dataset, weights_only=True, mmap=True)
    ids_path = settings.output_dir / "endpoint_ids.npy"
    if ids_path.exists():
        node_pairs = np.load(ids_path)
        report = json.loads((settings.output_dir / "mapping.json").read_text())
    else:
        node_pairs, report = match_endpoint_ids(data["features"], embeddings)
        np.save(ids_path, node_pairs)
        (settings.output_dir / "mapping.json").write_text(json.dumps(report, indent=2))
    print("Mapping:", report, flush=True)
    if report["unmatched_vector_types"]:
        raise ValueError(
            "Some endpoint vectors are absent from this embeddings archive."
        )
    # Ambiguous words remain missing: exact archive membership does not identify a word.

    # Compute each word-form graph separately and place rows back in original order.
    local_output, all_output = None, None
    profiles = {}
    for lemmatized in (False, True):
        print("Preparing full-graph features; lemmatized =", lemmatized, flush=True)
        graph = load_network(EdgeConstraints(lemmatized=lemmatized), settings.graph_dir)
        mask = data["features"][
            :, COST_FEATURE_SLICES["lemmatized"].start
        ].numpy() == int(lemmatized)
        local, geometry, local_names, landmark_names, landmarks = (
            pair_structural_features(
                graph, node_pairs[mask], settings.landmarks, settings.seed
            )
        )
        if local_output is None:
            local_output = np.zeros((len(node_pairs), local.shape[1]), dtype=np.float32)
            all_output = np.zeros(
                (len(node_pairs), local.shape[1] + geometry.shape[1]), dtype=np.float32
            )
        local_output[mask] = local
        assert all_output is not None
        all_output[mask] = np.column_stack((local, geometry))
        profiles[str(lemmatized)] = landmarks
        del graph
    assert local_output is not None and all_output is not None
    metadata = {
        "dataset_sha256": inputs["dataset"],
        "input_fingerprints": inputs,
        "scope": "complete raw/lemma graph; not filtered by row lexical/POS masks",
        "landmark_ids": profiles,
        "mapping": report,
    }
    torch.save(
        {**metadata, "features": torch.from_numpy(local_output), "schema": local_names},
        settings.output_dir / "local_features.pt",
    )
    torch.save(
        {
            **metadata,
            "features": torch.from_numpy(all_output),
            "schema": local_names + landmark_names,
        },
        settings.output_dir / "all_features.pt",
    )
    print("Saved structural sidecars", flush=True)


if __name__ == "__main__":
    # Validate file locations and preparation controls before opening large artifacts.
    prepare(CliApp.run(PreparationSettings))
