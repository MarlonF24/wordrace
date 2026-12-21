"""Compare target-neighbourhood evidence and legal-move supervision with fresh final targets.

Each recipe shares labels and target partitions. Independent CPU processes assess
whole rule cases. Parallel timings measure throughput; serial checks are retained
for deployment decisions. Existing completed datasets are migrated explicitly,
without adding old-format handling to serving or model implementations.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.db import EMBEDDING_DIMENSION
from search_agent.search.contracts import (
    CollideSearchPolicy,
    SearchPolicies,
    SearchPolicy,
)
from search_agent.search.deep_learn.artifacts import freeze_json, sha256_file
from search_agent.search.deep_learn.data.route_examples import (
    RouteDataSettings,
    RuleCase,
    assemble,
    generate,
    prepare_tables,
    rule_cases,
)
from search_agent.search.deep_learn.evaluation.search import (
    Candidate,
    load_candidate,
    prediction_report,
    route_report,
    write_route_report,
)
from search_agent.search.deep_learn.experiments.round import (
    RoundSettings,
    execute,
    export_candidate,
)
from search_agent.search.deep_learn.features.graph.lookup import (
    GraphFeatureLookup,
    GraphFeatureSettings,
)
from search_agent.search.deep_learn.features.schema import COST_FEATURE_COUNT
from search_agent.search.deep_learn.models.config import (
    FeatureInputs,
    ResidualMLPSettings,
)
from search_agent.search.deep_learn.training.config import (
    DataSettings,
    ExperimentSettings,
    TrainingSettings,
)
from search_agent.search.deep_learn.training.fit import FitRecipe
from search_agent.search.deep_learn.training.objectives import ObjectiveSettings
from search_agent.search.deep_learn.training.trees import TreeSettings

# The matched control is always retained in assessments, including fresh final queries.
CONTROL_MODEL_NAME = "boost-control"


class Settings(BaseSettings):
    """Locate a fresh round, immutable completed inputs and the graph resource snapshot.

    Attributes:
        root: Output directory for migration, fits, reports and a selected serving bundle.
        previous: Completed broad round supplying exact labels and shared graph arrays.
        inputs: Original resource directory with corrected graph and embedding exports.
        workers: Maximum number of independent single-thread CPU workers.
        reserve_memory_mib: RAM kept available for VS Code, the operating system
            and temporary allocations while loading graphs.
        worker_memory_mib: Estimated additional RAM required by each CPU worker.
            The available memory limits concurrency below ``workers`` when needed.
        landmarks: Number of background reference words in the source tables.
        mode: Complete run or one isolated preparation stage.
        stage: Dataset partition handled by a preparation worker.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    root: Path
    previous: Path
    inputs: Path
    workers: PositiveInt = 16
    reserve_memory_mib: PositiveInt = 6144
    worker_memory_mib: PositiveInt = 1792
    landmarks: PositiveInt = 32
    mode: Literal["run", "prepare"] = "run"
    stage: Literal["training", "validation", "test"] = "training"


def prepare_partition(settings: Settings) -> None:
    """Drop the retired product block and add bounded target evidence to unchanged labels."""
    root, previous, stage = settings.root, settings.previous, settings.stage
    destination = root / "data" / stage
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "complete.json").exists():
        return
    source = previous / "data" / stage
    payload = torch.load(source / "dataset.pt", mmap=True, weights_only=True)
    features = payload["features"]

    # The completed round recorded four 384-wide vectors. Remove precisely its product block.
    if features.shape[1] == COST_FEATURE_COUNT + EMBEDDING_DIMENSION:
        payload["features"] = torch.cat(
            (
                features[:, : 3 * EMBEDDING_DIMENSION],
                features[:, 4 * EMBEDDING_DIMENSION :],
            ),
            dim=1,
        )
    elif features.shape[1] != COST_FEATURE_COUNT:
        raise ValueError("The source dataset does not have the recorded input layout.")
    payload["feature_count"] = COST_FEATURE_COUNT
    torch.save(payload, destination / "dataset.pt")
    del payload, features
    digest = sha256_file(destination / "dataset.pt")
    metadata = torch.load(source / "examples.pt", weights_only=True)
    metadata["dataset_sha256"] = digest
    torch.save(metadata, destination / "examples.pt")

    # Retain exactly the champion's background/histogram inputs as the controlled baseline.
    baseline = GraphFeatureSettings(
        landmarks=settings.landmarks, filtered_local=False, relation_histograms=True
    )
    sidecar = torch.load(
        source / baseline.dataset_filename, mmap=True, weights_only=True
    )
    sidecar["dataset_sha256"] = digest
    torch.save(sidecar, destination / baseline.dataset_filename)
    enriched = baseline.model_copy(update={"target_neighbourhood": True})
    provider = GraphFeatureLookup.load(root / "data/tables", enriched)
    pairs = metadata["node_pairs"].numpy()
    cases = [
        RuleCase.model_validate(case)
        for case in json.loads((previous / "data/inputs.json").read_text())["cases"]
    ]
    result = np.lib.format.open_memmap(
        destination / "target-features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(pairs), enriched.column_count),
    )

    # Reuse target lookups within each rule case, preserving original row positions.
    for case in cases:
        selected = np.flatnonzero(metadata["profile_ids"].numpy() == case.identifier)
        if not len(selected):
            continue
        for target in np.unique(pairs[selected, 1]):
            rows = selected[pairs[selected, 1] == target]
            values = provider.bind_target(int(target), case.constraints)(pairs[rows, 0])
            np.testing.assert_allclose(
                values[:, : baseline.column_count],
                sidecar["features"][rows].numpy(),
                atol=1e-5,
            )
            result[rows] = values
        print(f"Prepared {stage} rule {case.identifier}", flush=True)
    result.flush()
    torch.save(
        {
            **sidecar,
            "features": torch.from_numpy(result),
            "schema": list(provider.schema()),
            "spec": enriched.model_dump(),
        },
        destination / enriched.dataset_filename,
    )
    del result
    (destination / "target-features.npy").unlink()
    (destination / "complete.json").write_text(
        json.dumps(
            {"rows": len(pairs), "source_sha256": sha256_file(source / "dataset.pt")}
        )
    )


def available_workers(settings: Settings) -> int:
    """Use spare CPU and RAM while reserving memory for VS Code and graph-loading peaks."""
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


def generate_rule_shard(arguments: tuple[RouteDataSettings, Path]) -> str:
    """Generate one disjoint rule catalogue in an isolated output directory."""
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
    settings: Settings, source: RouteDataSettings, rules: list[RuleCase]
) -> None:
    """Generate independent rule shards concurrently, then assemble their unchanged labels."""
    if (source.output_dir / "ready.json").exists():
        return
    # Prepare the immutable tables once. Every generator reads the same files.
    source.output_dir.mkdir(parents=True, exist_ok=True)
    vertices = (
        pl.scan_parquet(source.graph_dir / "wiktionary_nodes.parquet")
        .select(pl.len())
        .collect()
        .item()
    )
    prepare_tables(source, vertices)
    workers = min(available_workers(settings), len(rules))
    jobs = []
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


def assess_worker(
    arguments: tuple[list[Candidate], Settings, int, str, int, Path | None, int, int],
) -> str:
    """Run one rule shard in a process with independently loaded immutable assets."""
    candidates, settings, partition, name, limit, fresh, worker, workers = arguments
    torch.set_num_threads(1)
    # Retain the matched feature control even after selecting a smaller finalist list.
    if not any(
        candidate.directory.name == CONTROL_MODEL_NAME for candidate in candidates
    ):
        control = load_candidate(settings.root / "fits" / CONTROL_MODEL_NAME)
        candidates = [
            *candidates,
            control.model_copy(update={"search": candidates[0].search}),
        ]
    output = settings.root / name / f"worker-{worker}"
    route_report(
        candidates,
        settings.root,
        settings.inputs / "resources/graph",
        settings.inputs / "resources/vertex_embeddings.npy",
        partition,
        output,
        500,
        ("regular", "collide") if fresh else ("regular",),
        fresh=fresh,
        case_limit=limit or None,
        case_shard=(worker, workers),
    )
    return str(output / "queries.parquet")


def assess(
    candidates: list[Candidate],
    settings: Settings,
    partition: int,
    name: str,
    limit: int = 0,
    fresh: Path | None = None,
) -> pl.DataFrame:
    """Parallelize independent rule cases and merge them with the standard report writer."""
    workers = min(available_workers(settings), limit or settings.workers)

    # Keep completed case results independent of worker assignments on a resumed run.
    cases = settings.root / name / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    for path in (settings.root / name).glob("worker-*/case-*.parquet"):
        destination = cases / path.name
        if not destination.exists():
            path.rename(destination)
    jobs = [
        (candidates, settings, partition, name, limit, fresh, worker, workers)
        for worker in range(workers)
    ]
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        paths = list(pool.map(assess_worker, jobs))
    return write_route_report(
        pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed"),
        settings.root / name,
    )


def plan(settings: Settings) -> list[FitRecipe]:
    """Declare matched feature and objective comparisons around the previous winner."""
    baseline = GraphFeatureSettings(
        landmarks=settings.landmarks, filtered_local=False, relation_histograms=True
    )
    enriched = baseline.model_copy(update={"target_neighbourhood": True})
    recipes = []
    for name, spec, language, leaves in (
        (CONTROL_MODEL_NAME, baseline, True, 31),
        ("boost-target", enriched, True, 31),
        ("boost-target-wide", enriched, True, 63),
        ("boost-target-graph-only", enriched, False, 31),
    ):
        data = DataSettings(
            path=settings.root / "data/training/dataset.pt",
            examples_path=settings.root / "data/training/examples.pt",
            structural_path=settings.root / "data/training" / spec.dataset_filename,
            split_seed=4139,
            validation_fraction=0.125,
            test_fraction=0.125,
        )
        recipes.append(
            FitRecipe(
                hypothesis="Matched target-neighbourhood comparison.",
                features=spec,
                settings=TreeSettings(
                    data=data,
                    output_dir=settings.root / "fits" / name,
                    language=language,
                    leaves=leaves,
                ),
            )
        )
    for name, spec, ranking in (
        ("neural-control", baseline, 0),
        ("neural-target", enriched, 0),
        ("neural-target-ranking", enriched, 1),
    ):
        data = recipes[0].settings.data.model_copy(
            update={
                "structural_path": settings.root
                / "data/training"
                / spec.dataset_filename
            }
        )
        recipes.append(
            FitRecipe(
                hypothesis="Isolate target evidence and legal-move ranking while retaining calibrated costs.",
                features=spec,
                settings=ExperimentSettings(
                    data=data,
                    model=ResidualMLPSettings(
                        features=FeatureInputs(
                            language=False, graph_feature_count=spec.column_count
                        ),
                        width=128,
                        blocks=1,
                    ),
                    objective=ObjectiveSettings(ranking_weight=ranking),
                    training=TrainingSettings(epochs=32, patience=5, accelerator="gpu"),
                    output_dir=settings.root / "fits" / name,
                ),
            )
        )
    return recipes


def launch(settings: Settings) -> None:
    """Fit controls and targeted candidates, select on development data, then assess fresh rules/targets."""
    if settings.mode == "prepare":
        prepare_partition(settings)
        return
    root = settings.root
    root.mkdir(parents=True, exist_ok=True)
    freeze_json(
        root / "settings.json",
        settings.model_dump_json(
            indent=2, exclude={"workers", "reserve_memory_mib", "worker_memory_mib"}
        ),
    )
    (root / "execution.json").write_text(
        settings.model_dump_json(
            indent=2, include={"workers", "reserve_memory_mib", "worker_memory_mib"}
        )
    )
    data = root / "data"
    data.mkdir(exist_ok=True)
    if not (data / "tables").exists():
        (data / "tables").symlink_to(
            settings.previous / "data/tables", target_is_directory=True
        )
    shutil.copyfile(settings.previous / "data/inputs.json", data / "inputs.json")

    # Isolated sequential migration limits peak memory before training starts.
    import subprocess

    for stage in ("training", "validation", "test"):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__)),
                *CliApp.serialize(
                    settings.model_copy(update={"mode": "prepare", "stage": stage})
                ),
            ],
            check=True,
        )
    recipes = plan(settings)
    freeze_json(
        root / "plan.json",
        json.dumps([recipe.model_dump(mode="json") for recipe in recipes], indent=2),
    )
    policies = SearchPolicies(
        regular=SearchPolicy(heuristic_weight=8),
        collide=CollideSearchPolicy(heuristic_weight=0, alternate_lanes=True),
    )
    candidates = [
        execute(recipe, root).model_copy(update={"search": policies})
        for recipe in recipes
    ]
    prediction_report(candidates, root, 1, root / "development-predictions")
    summary = assess(candidates, settings, 1, "development-routes", limit=24)
    eligible = summary.filter(
        pl.col("model").is_in([candidate.directory.name for candidate in candidates])
    )
    order = (
        eligible.group_by("model")
        .agg(
            pl.col("success_rate").mean(),
            pl.col("extra_moves").mean(),
            pl.col("p95_ms").mean(),
        )
        .sort(
            ["success_rate", "extra_moves", "p95_ms"], descending=[True, False, False]
        )["model"]
        .to_list()
    )
    selected = [
        next(candidate for candidate in candidates if candidate.directory.name == name)
        for name in order[:2]
    ]
    freeze_json(
        root / "selection.json",
        json.dumps(
            [candidate.model_dump(mode="json") for candidate in selected], indent=2
        ),
    )

    # New target words and previously unsampled rule combinations prevent reusing exposed final outcomes.
    fresh = root / "fresh"
    source_settings = RouteDataSettings(
        graph_dir=settings.inputs / "resources/graph",
        embeddings=settings.inputs / "resources/vertex_embeddings.npy",
        background_dir=settings.inputs / "data",
        output_dir=fresh,
        shared_tables=data / "tables",
        landmarks=settings.landmarks,
        goals=96,
        rows_per_goal=32,
        mixed_training_families=0,
        heldout_families=16,
        all_dictionary_words=True,
        include_relation_histograms=True,
        exclude_goals=settings.previous / "data/goals.npy",
        seed=9817,
    )
    prior = [
        RuleCase.model_validate(case).constraints
        for case in json.loads((data / "inputs.json").read_text())["cases"]
    ]
    rules = [
        case.model_copy(update={"target_count": 96})
        for case in rule_cases(source_settings)
        if case.stage == "test" and case.constraints not in prior
    ]
    if len(rules) < 16:
        raise ValueError(
            "Too few genuinely new rule configurations for final assessment."
        )
    rules_path = root / "fresh-rules.json"
    freeze_json(
        rules_path,
        json.dumps([rule.model_dump(mode="json") for rule in rules], indent=2),
    )
    generate_fresh(
        settings, source_settings.model_copy(update={"rules_path": rules_path}), rules
    )

    # Reuse the same preparation entry point for current-layout fresh labels and sidecars.
    view = root / "fresh-view"
    (view / "data").mkdir(parents=True, exist_ok=True)
    (view / "data/inputs.json").write_text((fresh / "inputs.json").read_text())
    (view / "data/test").symlink_to(fresh / "test", target_is_directory=True)
    (view / "data/tables").symlink_to(data / "tables", target_is_directory=True)
    destination = root / "fresh-prepared"
    (destination / "data").mkdir(parents=True, exist_ok=True)
    (destination / "data/tables").symlink_to(data / "tables", target_is_directory=True)
    prepare_partition(
        settings.model_copy(
            update={"root": destination, "previous": view, "stage": "test"}
        )
    )
    (destination / "data/inputs.json").write_text((fresh / "inputs.json").read_text())
    assess(selected, settings, 2, "fresh-routes", fresh=destination / "data")

    from search_agent.search.deep_learn.evaluation.compact_search import (
        benchmark_compact,
    )

    benchmark_compact(
        root / "fresh-routes/queries.parquet",
        {case.identifier: case.constraints for case in rules},
        source_settings.graph_dir / "wiktionary_nodes.parquet",
        data / "tables",
        root / "compact-queries.parquet",
    )

    # Serial cases provide a CPU-latency check after concurrent throughput assessment.
    serial = settings.model_copy(update={"workers": 1})
    assess(selected, serial, 1, "serial-routes", limit=12)
    round_settings = RoundSettings(
        root=root,
        inputs=settings.inputs,
        previous=settings.previous,
        teacher=settings.previous / "confirmation/shared32-seed42/candidate_model.pt",
        baseline=settings.previous / "deployed.pt",
    )
    for candidate in selected:
        export_candidate(
            candidate,
            round_settings,
            policies,
            root / "serving-candidates" / candidate.directory.name,
        )
    (root / "complete.json").write_text(
        json.dumps(
            {
                "selected": [candidate.directory.name for candidate in selected],
                "deployed": False,
            }
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    launch(CliApp.run(Settings))
