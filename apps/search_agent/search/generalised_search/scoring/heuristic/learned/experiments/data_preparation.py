"""Prepare examples that teach the model how many moves a route takes.

First measure the dictionary graph once for each word form. Then divide the
game rules among workers. Each worker saves separate results for its rules so
that a restart can reuse completed work. Assemble those results into training,
validation and test sets with the same word numbers throughout.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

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
    generate,
)
from ..features.graph.index import (
    WORD_FORMS,
    GraphFeatureIndex,
    background_index_path,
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
    identity.verify_nodes(graph_dir / GRAPH_NODES_FILENAME)
    identity.verify_edges(graph_dir / GRAPH_EDGES_FILENAME)
    directory = inputs / BACKGROUND_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)

    # Record which graph supplied the word IDs. Reusing the same row numbers
    # with a different export could assign measurements to the wrong words.
    freeze_json(
        directory / "cached-index-provenance.json", identity.model_dump_json(indent=2)
    )
    for name in WORD_FORMS:
        path = background_index_path(directory, name)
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
        graph = load_network(EdgeConstraints(lemmatized=name == "lemma"), graph_dir)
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
    """Prepare examples using the number of workers this host can support.

    Args:
        settings: CPU and memory limits used to choose the worker count.
        data: Graph, sampling settings and destination for the finished files.
        minimum_free_gib: Free space required on the output filesystem before
            starting or resuming an incomplete run.

    Raises:
        RuntimeError: There is too little space to start writing examples.
        ValueError: Existing results came from a different set of inputs.
    """
    # A completed run needs no additional space. Still let generate check
    # the saved inputs before trusting results from this directory.
    data.output_dir.mkdir(parents=True, exist_ok=True)
    if (
        not (data.output_dir / "ready.json").exists()
        and shutil.disk_usage(data.output_dir).free < minimum_free_gib * 1024**3
    ):
        raise RuntimeError("Insufficient free disk space for the next dataset stage.")

    generate(data, workers=available_workers(settings))
