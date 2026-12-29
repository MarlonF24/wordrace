"""Prepare examples that teach the model how many moves a route takes.

First measure the dictionary graph once for each word form. Then divide the
game rules among workers. Each worker saves separate results for its rules so
that a restart can reuse completed work. Assemble those results into training,
validation and test sets with the same word numbers throughout.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.graph.artifacts import (
    GRAPH_EDGES_FILENAME,
    GRAPH_NODES_FILENAME,
    GraphIdentity,
)
from search_agent.search.network_analysis.analysis import load_network

from ..artifacts import (
    freeze_json,
)
from ..data.route_examples import (
    RouteExampleSettings,
    RuleCase,
    assemble,
    generate,
    prepare_tables,
    rule_cases,
)
from ..features.graph.index import (
    GraphFeatureIndex,
)
from . import BACKGROUND_DIRECTORY, GRAPH_DIRECTORY


class ExperimentWorkerSettings(BaseSettings):
    """Locate worker outputs and limit CPU concurrency by available memory."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    root: Path
    """Directory containing worker logs, shards, and assembled stage outputs."""
    workers: PositiveInt = 8
    """Maximum concurrent worker processes; available CPU and memory can reduce it."""
    reserve_memory_mib: PositiveInt = 6144
    """RAM retained for the operating system and temporary graph-loading allocations."""
    worker_memory_mib: PositiveInt = 1792
    """Estimated additional RAM required by each data or assessment worker."""


def available_workers(settings: ExperimentWorkerSettings) -> int:
    """Estimate how many workers fit on this Linux host, with a minimum of one.

    Allow two CPUs for other work and leave the configured amount of memory
    free when possible. The reported count never exceeds the requested count.
    """
    memory = dict(
        line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
    )
    available_mib = int(memory["MemAvailable"].split()[0]) // 1024
    memory_slots = max(
        1, (available_mib - settings.reserve_memory_mib) // settings.worker_memory_mib
    )
    count = min(
        settings.workers, max(1, len(os.sched_getaffinity(0)) - 2), memory_slots
    )
    print(
        json.dumps(
            {
                "evaluation_workers": count,
                "available_memory_mib": available_mib,
                "reserved_memory_mib": settings.reserve_memory_mib,
            }
        ),
        flush=True,
    )
    return count


def generate_rule_shard(arguments: tuple[RouteExampleSettings, Path]) -> str:
    """Write examples for the rules assigned to this worker in its own directory."""
    settings, rules_path = arguments
    torch.set_num_threads(1)
    generate(settings.model_copy(update={"rules_path": rules_path}))
    return str(settings.output_dir)


def link_completed_shard(source: Path, destination: Path) -> None:
    """Reuse a generated shard on the same filesystem, marking it complete last.

    ``source`` must contain a finished shard. An unfinished destination is replaced.
    Hard links share the immutable arrays without copying their contents.
    """
    if (destination / "complete.json").exists():
        return

    # An interruption may leave arrays without their matching labels or other columns.
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(
        source,
        destination,
        copy_function=os.link,
        ignore=shutil.ignore_patterns("complete.json"),
    )
    os.link(source / "complete.json", destination / "complete.json")


def generate_fresh(
    settings: ExperimentWorkerSettings,
    source: RouteExampleSettings,
    rules: list[RuleCase],
) -> None:
    """Generate independent rule shards concurrently, then assemble their unchanged labels."""
    if (source.output_dir / "ready.json").exists():
        return
    # Prepare the immutable tables once. Every generator reads the same files.
    source.output_dir.mkdir(parents=True, exist_ok=True)
    vertices = (
        pl.scan_parquet(source.graph_dir / GRAPH_NODES_FILENAME)
        .select(pl.len())
        .collect()
        .item()
    )
    prepare_tables(source, vertices)
    workers = min(available_workers(settings), len(rules))
    jobs: list[tuple[RouteExampleSettings, Path]] = []
    for index in range(workers):
        directory = (
            settings.root / "fresh-workers" / f"pool-{workers}" / f"worker-{index}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "tables").exists():
            (directory / "tables").symlink_to(
                source.output_dir / "tables", target_is_directory=True
            )
        catalogue = directory / "rules.json"
        selected = rules[index::workers]

        # Reuse completed labels when a restart changes how rules are distributed.
        for rule in selected:
            destination = directory / "shards" / str(rule.identifier)
            completed = next(
                (settings.root / "fresh-workers").glob(
                    f"pool-*/worker-*/shards/{rule.identifier}/complete.json"
                ),
                None,
            )
            if completed is not None:
                link_completed_shard(completed.parent, destination)
        freeze_json(
            catalogue,
            json.dumps([rule.model_dump(mode="json") for rule in selected], indent=2),
        )
        jobs.append(
            (
                source.model_copy(
                    update={"output_dir": directory, "shared_tables": None}
                ),
                catalogue,
            )
        )
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        outputs = list(pool.map(generate_rule_shard, jobs))

    # Each worker samples the same frozen target pool and owns distinct rule-case IDs.
    fresh = source.output_dir
    fresh.mkdir(exist_ok=True)
    goals = np.load(Path(outputs[0]) / "goals.npy")
    for output in map(Path, outputs):
        np.testing.assert_array_equal(np.load(output / "goals.npy"), goals)
        for shard in (output / "shards").iterdir():
            destination = fresh / "shards" / shard.name
            link_completed_shard(shard, destination)
    np.save(fresh / "goals.npy", goals)
    if not (fresh / "tables").exists():
        (fresh / "tables").symlink_to(
            settings.root / "data/tables", target_is_directory=True
        )
    manifest = json.loads((Path(outputs[0]) / "inputs.json").read_text())
    manifest.update(
        settings=source.model_dump(mode="json"),
        cases=[rule.model_dump(mode="json") for rule in rules],
    )
    (fresh / "inputs.json").write_text(json.dumps(manifest, indent=2))
    assemble(source, rules, "test")
    (fresh / "ready.json").write_text(
        json.dumps({"cases": len(rules), "goals": len(goals)})
    )


def prepare_backgrounds(inputs: Path, landmarks: int) -> None:
    """Save measurements for two graphs of the whole dictionary.

    In one graph a link on "eats" leads to "eats". In the other it leads
    to its lemma, "eat". Both include every section and part of speech.
    The model uses these measurements even when a game allows fewer moves.

    Args:
        inputs: Directory containing the exported graph. The function saves
            both sets of measurements under this directory and checks any
            existing files before reusing them.
        landmarks: Number of reference words used to measure distances.

    Raises:
        ValueError: The saved measurements describe a different export,
            have the wrong number of rows or cannot supply the requested
            number of reference words.
    """
    # Verify both source files before recording which graph the measurements describe.
    graph_dir = inputs / GRAPH_DIRECTORY
    identity = GraphIdentity.read(graph_dir)
    identity.verify_nodes(graph_dir / "nodes.parquet")
    identity.verify_edges(graph_dir / GRAPH_EDGES_FILENAME)
    directory = inputs / BACKGROUND_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)

    # Record which graph supplied the word IDs. Reusing the same row numbers
    # with a different export could assign measurements to the wrong words.
    freeze_json(
        directory / "cached-index-provenance.json", identity.model_dump_json(indent=2)
    )
    for form, name in ((False, "raw"), (True, "lemma")):
        path = directory / f"normal-all-{name}" / "index.npz"
        if path.exists():
            index = GraphFeatureIndex.load(path)
            index.schema(landmarks)
            if len(index.local) != identity.vertex_count:
                raise ValueError(
                    "Background index rows differ from the identified graph."
                )
            continue

        # Measure links in their original direction even if a later search
        # works backwards from the target.
        graph = load_network(EdgeConstraints(lemmatized=form), graph_dir)
        index = GraphFeatureIndex.build(graph, landmarks, 42)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish only a complete index so an interrupted save can be retried.
        temporary = path.with_name(".index.npz")
        index.save(temporary)
        temporary.replace(path)


def prepare_data(
    settings: ExperimentWorkerSettings,
    data: RouteExampleSettings,
    minimum_free_gib: int = 32,
) -> None:
    """Generate disjoint rule shards and assemble all three dataset stages.

    The shared shard runner assembles the test stage. Training and validation
    are assembled explicitly from the same frozen catalogue and target pool.
    Completed shards and dataset stages can be reused after interruption.
    """
    if all(
        (data.output_dir / stage / "ready.json").exists()
        for stage in ("training", "validation", "test")
    ):
        return
    settings.root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(settings.root).free < minimum_free_gib * 1024**3:
        raise RuntimeError("Insufficient free disk space for the next dataset stage.")
    catalogue = rule_cases(data)

    # Use isolated workers so graph-generation memory is released before fitting.
    generate_fresh(settings, data, catalogue)
    for stage in ("training", "validation"):
        assemble(data, catalogue, stage)

    # The global stages and per-case shards retain every row; worker aggregates
    # duplicate those rows and otherwise consume another complete dataset's space.
    removed: list[str] = []
    for worker in (settings.root / "fresh-workers").glob("pool-*/worker-*"):
        for stage in ("training", "validation", "test"):
            aggregate = worker / stage
            if aggregate.is_dir() and not aggregate.is_symlink():
                shutil.rmtree(aggregate)
                removed.append(str(aggregate.relative_to(settings.root)))
    (settings.root / "pruned-worker-aggregates.json").write_text(
        json.dumps(removed, indent=2) + "\n"
    )
