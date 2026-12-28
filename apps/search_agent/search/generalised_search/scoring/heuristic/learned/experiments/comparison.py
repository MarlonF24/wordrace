"""Compare target-neighbourhood evidence and legal-move supervision with fresh final targets.

Each recipe shares labels and target partitions. Independent CPU processes assess
whole rule cases. Parallel timings measure throughput; serial checks are retained
for deployment decisions. Feature preparation adds target-neighborhood columns
without changing the common labels, partitions, or base feature meanings.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import PositiveInt
from pydantic_settings import CliApp, SettingsConfigDict
from search_agent.search.contracts import (
    CollideSearchPolicy,
    SearchPolicies,
    SearchPolicy,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    freeze_json,
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples import (
    RouteDataSettings,
    RuleCase,
    rule_cases,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.search import (
    Candidate,
    load_candidate,
    prediction_report,
    route_report,
    write_route_report,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.data import (
    WorkerSettings,
    available_workers,
    generate_fresh,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.runner import (
    execute,
    export_candidate,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    GraphFeatureLookup,
    GraphFeatureSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    FeatureInputs,
    ResidualMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    DataSettings,
    ExperimentSettings,
    TrainingSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.fit import (
    FitRecipe,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.objectives import (
    ObjectiveSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.trees import (
    TreeSettings,
)

# The matched control is always retained in assessments, including fresh final queries.
CONTROL_MODEL_NAME = "boost-control"
"""Candidate name identifying the control recipe in the targeted experiment suite."""


class Settings(WorkerSettings):
    """Compare model recipes using one prepared dataset and its graph resources."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    dataset: Path
    """Prepared dataset directory containing stages, inputs.json, and shared tables."""
    inputs: Path
    """Resource directory containing the identified graph and aligned word vectors."""
    landmarks: PositiveInt = 32
    """Number of background reference words in the source tables."""
    mode: Literal["run", "prepare"] = "run"
    """Complete run or one isolated preparation stage."""
    stage: Literal["training", "validation", "test"] = "training"
    """Dataset partition handled by a preparation worker."""


def prepare_partition(settings: Settings) -> None:
    """Add bounded target evidence while retaining current-format labels and base inputs."""
    root, dataset, stage = settings.root, settings.dataset, settings.stage
    destination = root / "data" / stage
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "complete.json").exists():
        return
    source = dataset / stage
    # Candidate feature comparisons share the exact same label and partition files.
    shutil.copyfile(source / "dataset.pt", destination / "dataset.pt")
    shutil.copyfile(source / "examples.pt", destination / "examples.pt")
    metadata = torch.load(source / "examples.pt", weights_only=True)

    # Use the same background and relation inputs for every matched control.
    baseline = GraphFeatureSettings(
        landmarks=settings.landmarks, filtered_local=False, relation_histograms=True
    )
    sidecar = torch.load(
        source / baseline.dataset_filename, mmap=True, weights_only=True
    )
    shutil.copyfile(
        source / baseline.dataset_filename, destination / baseline.dataset_filename
    )
    enriched = baseline.model_copy(update={"target_neighbourhood": True})
    provider = GraphFeatureLookup.load(root / "data/tables", enriched)
    pairs = metadata["node_pairs"].numpy()
    cases = [
        RuleCase.model_validate(case)
        for case in json.loads((dataset / "inputs.json").read_text())["cases"]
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


def assess_worker(
    arguments: tuple[
        list[Candidate],
        Settings,
        int,
        str,
        int,
        Path | None,
        int,
        int,
        tuple[str, ...] | None,
    ],
) -> str:
    """Run one rule shard in a process with independently loaded immutable assets."""
    candidates, settings, partition, name, limit, fresh, worker, workers, modes = (
        arguments
    )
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
        modes or (("regular", "collide") if fresh else ("regular",)),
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
    modes: tuple[str, ...] | None = None,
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
        (candidates, settings, partition, name, limit, fresh, worker, workers, modes)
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
    """Declare matched comparisons of target features and ranking objectives."""
    baseline = GraphFeatureSettings(
        landmarks=settings.landmarks, filtered_local=False, relation_histograms=True
    )
    enriched = baseline.model_copy(update={"target_neighbourhood": True})
    recipes: list[FitRecipe] = []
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
            settings.dataset / "tables", target_is_directory=True
        )
    shutil.copyfile(settings.dataset / "inputs.json", data / "inputs.json")

    # Prepare feature sidecars in separate processes to release memory between stages.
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
        collide=CollideSearchPolicy(ordering="uniform_cost", alternate_lanes=True),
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
        include_relation_histograms=True,
        exclude_goals=settings.dataset / "goals.npy",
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
    destination = root / "fresh-prepared"
    (destination / "data").mkdir(parents=True, exist_ok=True)
    (destination / "data/tables").symlink_to(data / "tables", target_is_directory=True)
    prepare_partition(
        settings.model_copy(
            update={"root": destination, "dataset": fresh, "stage": "test"}
        )
    )
    (destination / "data/inputs.json").write_text((fresh / "inputs.json").read_text())
    assess(selected, settings, 2, "fresh-routes", fresh=destination / "data")

    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.compact_search import (
        benchmark_compact,
    )

    benchmark_compact(
        root / "fresh-routes/queries.parquet",
        {case.identifier: case.constraints for case in rules},
        source_settings.graph_dir / "nodes.parquet",
        data / "tables",
        root / "compact-queries.parquet",
    )

    # Serial cases provide a CPU-latency check after concurrent throughput assessment.
    serial = settings.model_copy(update={"workers": 1})
    assess(selected, serial, 1, "serial-routes", limit=12)
    for candidate in selected:
        export_candidate(
            candidate,
            settings.inputs,
            root / "data/tables",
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
