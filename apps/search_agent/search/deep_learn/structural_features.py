"""Add graph information to word-pair datasets that contain only word vectors.

An endpoint is the source or target word of one example. The base tensor format
stores vectors without endpoint word IDs, so preparation matches them to the embeddings
archive. A match is accepted only when exactly one graph word has that vector.
Missing or ambiguous matches receive explicit flags instead of a guessed word.

The extra inputs are written to separate files, called sidecars, with exactly
the original row order. Each file includes the dataset hash and the ordered
column names so `training.CostDataModule` can verify it before appending columns.

Statistics use the complete displayed-word or base-form graph. They do not apply
each row's narrower field/POS mask. The graph includes evaluation vertices, but
feature preparation never reads labels or fits statistics to evaluation outcomes.
This known-graph setting is often called transductive learning.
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
    """Locate source files and choose the fixed graph reference words.

    Attributes:
        dataset: Tensor file containing base feature rows and labels. Preparation
            reads the features to recover endpoints and the word/base-form setting.
        embeddings_dump: PostgreSQL archive containing ml.embeddings. `pg_restore`
            streams its COPY text locally; a running database is not required.
        output_dir: Directory for reusable vertex/endpoint caches, input hashes,
            mapping coverage, and the two graph-feature sidecars. It must not be
            reused with different dataset, archive, or graph contents.
        graph_dir: Directory containing the node and edge Parquets defined by
            `igraph_search.GRAPH_NODES_FILENAME` and `GRAPH_EDGES_FILENAME`.
        landmarks: Number of distinct reference vertices sampled from the largest
            mutually reachable component of each graph. Must fit within that component.
        seed: NumPy seed for choosing landmarks. It does not change graph contents
            or which endpoint identities can be recovered.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    dataset: Path
    embeddings_dump: Path
    output_dir: Path
    graph_dir: Path = GRAPH_DATA_DIR
    landmarks: PositiveInt = 8
    seed: int = 42


def export_embeddings(dump: Path, nodes: pl.DataFrame, destination: Path) -> np.ndarray:
    """Read archived word vectors into a matrix indexed by graph vertex ID.

    Args:
        dump: PostgreSQL custom-format archive containing COPY ml.embeddings with
            word, graph_id, and embedding columns. Requires pg_restore on PATH.
        nodes: Graph-node table containing word and contiguous zero-based node_id
            columns. IDs determine matrix rows; the archived graph_id is not used.
        destination: NumPy cache file. An existing file is memory-mapped read-only;
            a new file is built under a temporary name and renamed after success.

    Returns:
        Float32 matrix of shape (graph_vertices, EMBEDDING_DIMENSION). Rows without
        an exact word-name match remain NaN. COPY-escaped word names are not decoded
        here; names that differ from the graph vocabulary remain unmatched.

    Raises:
        ValueError: Archive schema or vector width/values are invalid.
        RuntimeError: The archive stream cannot be read or pg_restore fails.

    Input-file identity is checked by `prepare`, not by this cache helper.
    """
    # Reuse an archive cache only after prepare has verified its source fingerprints.
    if destination.exists():
        return np.load(destination, mmap_mode="r")
    # Align words with exported vertex IDs; archived graph_id is not authoritative here.
    mapping = dict(zip(nodes["word"].to_list(), nodes["node_id"].to_list()))
    partial = destination.with_suffix(".partial.npy")
    matrix = np.lib.format.open_memmap(
        partial,
        mode="w+",
        dtype=np.float32,
        shape=(len(nodes), EMBEDDING_DIMENSION),
    )
    # Mark absent words explicitly before streaming the archive into known rows.
    matrix[:] = np.nan
    process = subprocess.Popen(
        ["pg_restore", "--data-only", "--table=embeddings", "--file=-", str(dump)],
        stdout=subprocess.PIPE,
        text=True,
    )
    if process.stdout is None:
        raise RuntimeError("Archive stream could not be opened.")
    # Read only the expected COPY section, ignoring archive headers and footers.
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
        # Only exact graph-name matches can supply a vertex embedding.
        word, _, vector = line.rstrip("\n").split("\t")
        node_id = mapping.get(word)
        if node_id is None:
            continue
        values = np.fromstring(vector.strip("[]"), sep=",", dtype=np.float32)
        # Reject malformed vectors before a partial cache can be published.
        if values.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(values).all():
            raise ValueError("Invalid archive embedding.")
        matrix[node_id] = values
        matched += 1
        if matched % 100_000 == 0:
            print("Loaded archive vectors:", matched, flush=True)
    if process.wait() != 0:
        raise RuntimeError("pg_restore failed while reading embeddings.")
    # Publish the completed matrix under its reusable cache filename.
    matrix.flush()
    partial.replace(destination)
    print("Archive vertices matched:", matched, flush=True)
    return matrix


def match_endpoint_ids(
    features: torch.Tensor, embeddings: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    """Recover a unique graph vertex for each source and target vector.

    Args:
        features: CPU feature tensor in `cost_model.COST_FEATURE_SLICES` order.
            Only the source and target embedding columns are inspected.
        embeddings: Archive-vector matrix indexed by graph vertex ID, as returned
            by `export_embeddings`. NaN rows represent absent archived vectors.

    Returns:
        A pair: an integer matrix of shape (examples, 2), then mapping counts.
        Columns are source and target IDs. -1 means no unique identity was recovered.
        Counts distinguish repeated endpoint occurrences from distinct vector types:
        endpoint_occurrences counts both endpoints of every row;
        matched_unique_occurrences counts those mapped to exactly one vertex;
        unmatched_vector_types counts vectors absent from the archive; and
        ambiguous_vector_types counts vectors shared by multiple archived words.

    A SHA-256 digest locates candidates; exact bytes confirm the match. Two words
    with identical vectors remain ambiguous even when every archived row is present.
    """
    # Index distinct endpoint vectors while remembering every row's two references.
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
    # Collect every matching word ID; several words can share exactly the same vector.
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
    # Assign an ID only for a single exact match, keeping ambiguity as -1.
    ids = np.full(hashes.shape, -1, dtype=np.int64)
    for side in range(2):
        ids[:, side] = [
            matches[digest.tobytes()][0]
            if len(matches.get(digest.tobytes(), [])) == 1
            else -1
            for digest in hashes[:, side]
        ]
    # Separate repeated endpoint occurrences from distinct missing/ambiguous vectors.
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
    """Describe both endpoints using graph connectivity and landmark distances.

    Args:
        graph: Directed graph whose vertex IDs match `node_pairs`. Parallel moves
            should already be collapsed. Every edge counts as one move.
        node_pairs: Integer matrix (examples, 2), with source IDs first and target IDs
            second. Use -1 for an endpoint whose word identity cannot be recovered.
        landmark_count: Number of distinct reference vertices chosen from the largest
            strongly connected component, where every vertex can reach every other.
        seed: NumPy seed for selecting those reference vertices reproducibly.

    Returns:
        Five values: local feature matrix, landmark feature matrix, local column
        names, landmark column names, and the chosen landmark vertex IDs. All rows
        retain `node_pairs` order, and both feature matrices use float32.

        Degrees count incoming/outgoing moves; component size counts mutually
        reachable vertices. The 13 local columns contain, for source then target:
        log(1 + incoming degree), log(1 + outgoing degree), log(1 + component size),
        no outgoing moves, no incoming moves, and missing identity. The last column
        says whether both known endpoints belong to the same strong component.

        For L landmarks, the second matrix has 8L + 1 columns. Each endpoint receives
        distances from/to every landmark as log(1 + distance), then matching finite-
        distance flags. The final column is log(1 + directed landmark lower bound).
        Missing endpoints have zero values and a local missing-identity flag.

    The lower bound uses the maximum nonnegative finite difference d(L,t)-d(L,s)
    or d(s,L)-d(t,L), computed before logarithms. For example, if a landmark reaches
    s in 2 moves and t in 5, s needs at least 3 moves to reach t. Numeric component
    IDs are compared only for equality; their numerical difference has no meaning.
    """
    # Describe each vertex by its incoming/outgoing moves and mutually reachable region.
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
    # Gather source then target values, replacing unknown IDs with
    # zero-plus-missing-flag.
    local_blocks = []
    for side in range(2):
        missing = node_pairs[:, side] < 0
        block = node_local[node_pairs[:, side].clip(0)].copy()
        block[missing] = 0
        local_blocks.append(np.column_stack((block, missing)))
    # Compare component membership only when both endpoint identities are known.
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
    # Compute landmark-to-word distances and word-to-landmark distances separately.
    forward = np.asarray(
        graph.distances(source=landmarks, mode="out"), dtype=np.float32
    ).T
    reverse = np.asarray(
        graph.distances(source=landmarks, mode="in"), dtype=np.float32
    ).T
    geometry = np.column_stack((forward, reverse))
    # Use reachability flags to distinguish an absent route from a genuine zero
    # distance.
    finite = np.isfinite(geometry)
    transformed = np.column_stack(
        (np.log1p(np.where(finite, geometry, 0)), finite)
    ).astype(np.float32)
    # Place each endpoint's reference distances in the original example order.
    landmark_blocks = []
    for side in range(2):
        block = transformed[node_pairs[:, side].clip(0)].copy()
        block[node_pairs[:, side] < 0] = 0
        landmark_blocks.append(block)
    source_geometry, target_geometry = (
        geometry[node_pairs[:, side].clip(0)] for side in range(2)
    )
    # Subtract only finite distances for known identities; infinity minus infinity is
    # invalid.
    valid = (
        np.isfinite(source_geometry)
        & np.isfinite(target_geometry)
        & np.all(node_pairs >= 0, axis=1, keepdims=True)
    )
    differences = np.zeros_like(source_geometry)
    np.subtract(target_geometry, source_geometry, out=differences, where=valid)
    # Reverse the sign for word-to-landmark distances to obtain the directed bound.
    differences[:, landmark_count:] *= -1
    bound = np.log1p(differences.max(axis=1).clip(0))
    # Name columns in exactly the order used to build the numeric blocks.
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
    """Write row-aligned graph-feature files with verifiable input identities.

    Args:
        settings: Source locations, output cache directory, and landmark choices.

    Side effects:
        Reads the embeddings archive and both raw/lemma graph modes. Writes input
        hashes, reusable NumPy caches, endpoint mapping counts, and two tensor files:
        local_features.pt holds local connectivity columns; all_features.pt adds
        landmark columns. Both include features, schema, dataset_sha256, graph/archive
        fingerprints, mapping coverage, scope, and landmark IDs for both modes.

    Raises:
        ValueError: The cache belongs to other source files, or a dataset endpoint
            vector is entirely absent from the archive. Ambiguous vectors are kept
            as missing identities rather than failing the whole preparation.
    """
    # Record hashes before reusing caches so row IDs cannot silently refer to other
    # inputs.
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
    # Read vertex names in ID order, then reuse or reconstruct the archived-vector
    # mapping.
    nodes = pl.read_parquet(settings.graph_dir / GRAPH_NODES_FILENAME).sort("node_id")
    embeddings = export_embeddings(
        settings.embeddings_dump, nodes, settings.output_dir / "vertex_embeddings.npy"
    )
    data = torch.load(settings.dataset, weights_only=True, mmap=True)
    # Reuse endpoint identities together with the report describing missing matches.
    ids_path = settings.output_dir / "endpoint_ids.npy"
    if ids_path.exists():
        node_pairs = np.load(ids_path)
        report = json.loads((settings.output_dir / "mapping.json").read_text())
    else:
        node_pairs, report = match_endpoint_ids(data["features"], embeddings)
        np.save(ids_path, node_pairs)
        (settings.output_dir / "mapping.json").write_text(json.dumps(report, indent=2))
    print("Mapping:", report, flush=True)
    # Entirely absent vectors indicate incompatible inputs; shared vectors stay flagged
    # missing.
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
    # Keep source identity, feature scope, and landmark choices beside both numeric
    # matrices.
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
