"""Run general-model preparation, controlled ablations and frozen final assessments.

Every neural candidate uses inputs defined for arbitrary masks. Validation holds
out targets and complete rule families. Only a frozen finalist list reaches final
rules and fresh target words. Each fit runs in a separate process.
"""

from __future__ import annotations

import asyncio
import json
import math
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.artifacts import freeze_json, sha256_file
from search_agent.search.deep_learn.data.route_examples import (
    RouteDataSettings,
    RuleCase,
    generate,
)
from search_agent.search.deep_learn.evaluation.search import (
    Candidate,
    load_candidate,
    prediction_report,
    route_report,
)
from search_agent.search.deep_learn.features.lookup import (
    GraphFeatureLookup,
    GraphFeatureSettings,
)
from search_agent.search.deep_learn.models.config import (
    AttentionLayers,
    EndpointAttentionSettings,
    EndpointProjection,
    FeatureInputs,
    ModelSettings,
    ResidualMLPSettings,
)
from search_agent.search.deep_learn.serving.config import SavedFile
from search_agent.search.deep_learn.serving.predictor import (
    SavedWordPredictor,
    ServingManifest,
)
from search_agent.search.deep_learn.training.config import (
    DataSettings,
    ExperimentSettings,
    TrainingSettings,
)
from search_agent.search.deep_learn.training.objectives import ObjectiveSettings
from search_agent.search.deep_learn.training.runner import run


class RoundSettings(BaseSettings):
    """Choose data, training and evaluation budgets for a controlled model comparison.

    Attributes:
        root: New experiment directory containing data, recipes, fits and reports.
        inputs: Previous round with corrected resources and unrestricted background indices.
        mode: Run the complete round, prepare data, fit one saved recipe, or
            measure a packaged candidate in a fresh process with serve-check.
        trial: Saved FitRecipe required by fit mode.
        goals: Initial distinct goals, partitioned by target for all candidate fits.
        fresh_goals: Additional final-assessment goals absent from initial data.
        rows_per_goal: Exact examples per target/rule, divisible by eight.
        landmarks: Largest shared reference count, normally 32.
        screening_epochs: Maximum training passes in the feature/architecture screen.
        confirmation_epochs: Maximum passes for each shortlisted family and both seeds.
        accelerator: CPU for the small preflight and GPU for full training.
        seed: Frozen data/mask generation seed, independent of model seeds.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    root: Path
    inputs: Path
    mode: Literal["run", "prepare", "fit", "serve-check"] = "run"
    trial: Path | None = None
    goals: int = Field(default=128, ge=3)
    fresh_goals: int = Field(default=128, ge=3)
    rows_per_goal: int = Field(default=64, ge=8, multiple_of=8)
    landmarks: int = Field(default=32, ge=1)
    screening_epochs: int = 20
    confirmation_epochs: int = 40
    accelerator: Literal["cpu", "gpu"] = "gpu"
    seed: int = 3127


class FitRecipe(BaseModel):
    """Combine one checked training recipe with its general input specification.

    Attributes:
        hypothesis: Human-readable question answered by this fit.
        settings: Complete existing training/data/model/objective settings.
        features: Background reference count and use of exact legal-neighbour
            counts. See `GraphFeatureSettings`. None is the rules-only control.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    hypothesis: str
    settings: ExperimentSettings
    features: GraphFeatureSettings | None


def recipes(settings: RoundSettings) -> list[FitRecipe]:
    """Construct controlled feature and model comparisons without override dictionaries."""
    root = settings.root
    small = min(8, settings.landmarks)

    # Declare complete architecture settings instead of interpreting string family names.
    compact = ResidualMLPSettings(
        features=FeatureInputs(language="none"), width=128, blocks=1
    )
    shared_small = GraphFeatureSettings(landmarks=small, filtered_local=False)
    shared_full = GraphFeatureSettings(
        landmarks=settings.landmarks, filtered_local=False
    )
    local_small = GraphFeatureSettings(landmarks=small)
    local_full = GraphFeatureSettings(landmarks=settings.landmarks)
    configurations: list[
        tuple[str, GraphFeatureSettings | None, ModelSettings, str]
    ] = [
        ("rules-only", None, compact, "Measure the information in rule masks alone."),
        (
            "shared8",
            shared_small,
            compact,
            "Measure background geometry with eight reference words.",
        ),
        (
            "shared32",
            shared_full,
            compact,
            "Isolate the value of more reference words.",
        ),
        (
            "shared8-local",
            local_small,
            compact,
            "Add exact counts of legal neighbours.",
        ),
        (
            "shared32-local",
            local_full,
            compact,
            "Combine background geometry and exact local inputs.",
        ),
        (
            "shared32-local-wide",
            local_full,
            ResidualMLPSettings(features=compact.features, width=256, blocks=2),
            "Test additional network capacity on identical inputs.",
        ),
        (
            "shared32-local-language",
            local_full,
            ResidualMLPSettings(width=128, blocks=1),
            "Measure the incremental value of language vectors.",
        ),
        (
            "shared32-local-attention",
            local_full,
            EndpointAttentionSettings(
                width=128,
                endpoint=EndpointProjection(width=64),
                attention=AttentionLayers(layers=1, heads=4),
            ),
            "Compare attention with the language MLP on matched inputs.",
        ),
    ]

    # All trials share graph/vector revisions and target partitions.
    graph_revision = sha256_file(
        settings.inputs / "resources/graph/wiktionary_edges.parquet"
    )
    embeddings_revision = sha256_file(
        settings.inputs / "resources/vertex_embeddings.npy"
    )
    result = []
    for name, spec, architecture, hypothesis in configurations:
        columns = (
            GraphFeatureLookup.load(root / "data/tables", spec).schema() if spec else ()
        )
        features = architecture.features.model_copy(
            update={"graph_feature_count": len(columns)}
        )
        model = architecture.model_copy(update={"features": features})

        # Select the row-aligned feature file matching this trial's graph settings.
        data = DataSettings(
            path=root / "data/training/dataset.pt",
            examples_path=root / "data/training/examples.pt",
            structural_path=root
            / f"data/training/features-{spec.landmarks}-{int(spec.filtered_local)}.pt"
            if spec
            else None,
            graph_revision=graph_revision,
            embeddings_revision=embeddings_revision,
            split_seed=settings.seed,
            validation_fraction=0.125,
            test_fraction=0.125,
            batch_size=1024,
        )
        result.append(
            FitRecipe(
                hypothesis=hypothesis,
                features=spec,
                settings=ExperimentSettings(
                    data=data,
                    model=model,
                    objective=ObjectiveSettings(balance_reachability=True),
                    training=TrainingSettings(
                        epochs=settings.screening_epochs,
                        learning_rate=3e-4,
                        patience=4,
                        accelerator=settings.accelerator,
                        seed=42,
                    ),
                    output_dir=root / "screening" / name,
                ),
            )
        )
    return result


def fit(recipe: FitRecipe) -> None:
    """Execute or resume one fit and record the serving inputs beside its weights."""
    settings = recipe.settings
    # Completed fits are reused, while interrupted fits resume their optimizer state.
    complete = settings.output_dir / "complete.json"
    if complete.exists():
        return
    checkpoint = settings.output_dir / "checkpoints/last.ckpt"
    if checkpoint.exists():
        settings = settings.model_copy(update={"checkpoint": checkpoint})
    run(settings)
    # Persist inference settings beside the weights for evaluation and packaging.
    candidate = Candidate(
        directory=settings.output_dir,
        features=recipe.features,
        language=settings.model.features.language != "none",
    )
    (settings.output_dir / "inference.json").write_text(
        candidate.model_dump_json(indent=2)
    )
    complete.write_text(json.dumps({"hypothesis": recipe.hypothesis}))


def execute(recipe: FitRecipe, root: Path) -> Candidate:
    """Run a saved immutable recipe in a subprocess so fit memory is released afterward."""
    # Freeze the exact recipe before launching a memory-isolated training process.
    name = recipe.settings.output_dir.name
    recipe_path = (
        root / "recipes" / f"{recipe.settings.output_dir.parent.name}-{name}.json"
    )
    freeze_json(recipe_path, recipe.model_dump_json(indent=2))
    started = time.monotonic()
    print(f"Starting {name}", flush=True)
    with (root / f"{name}.log").open("a") as log:
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "search_agent.search.deep_learn.experiments.round",
                "--mode",
                "fit",
                "--root",
                str(root),
                "--inputs",
                str(root),
                "--trial",
                str(recipe_path),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    report = {
        "trial": name,
        "seconds": time.monotonic() - started,
        "return_code": process.returncode,
    }
    with (root / "fit-status.jsonl").open("a") as stream:
        stream.write(json.dumps(report) + "\n")
    print(json.dumps(report), flush=True)
    process.check_returncode()
    return load_candidate(recipe.settings.output_dir)


def rank_routes(frame: pl.DataFrame) -> list[str]:
    """Rank equal-weight rule scopes by solved fraction, then path excess and CPU time."""
    return (
        frame.filter(pl.col("model") != "breadth-first")
        .group_by("model")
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


def export_candidate(candidate: Candidate, settings: RoundSettings) -> None:
    """Package one fixed-seed candidate with general assets, never a rule catalogue."""
    # Package one network with the word mapping and shared tables it consumes.
    output = settings.root / "serving-candidate"
    output.mkdir(exist_ok=True)
    shutil.copyfile(candidate.directory / "candidate_model.pt", output / "model.pt")
    shutil.copyfile(
        settings.inputs / "resources/graph/wiktionary_nodes.parquet",
        output / "nodes.parquet",
    )
    tables = output / "tables"
    if not tables.exists():
        shutil.copytree(settings.root / "data/tables", tables)
    # Fingerprint numerical assets so serving detects changed or incomplete downloads.
    files = tuple(
        SavedFile(path=path.relative_to(output), sha256=sha256_file(path))
        for path in sorted(tables.rglob("*"))
        if path.suffix in {".npy", ".npz", ".json"}
    )
    manifest = ServingManifest(
        model=SavedFile(path=Path("model.pt"), sha256=sha256_file(output / "model.pt")),
        nodes=SavedFile(
            path=Path("nodes.parquet"), sha256=sha256_file(output / "nodes.parquet")
        ),
        tables=files,
        features=candidate.features,
    )
    (output / "serving.json").write_text(manifest.model_dump_json(indent=2))
    for filename in ("config.json", "identity.json", "inference.json"):
        shutil.copyfile(candidate.directory / filename, output / filename)


async def check_serving(settings: RoundSettings) -> None:
    """Measure a complete reload and public graph-only prediction path in a fresh process.

    This check validates checksummed packaged assets and arbitrary rule acceptance.
    CPU and resident-memory results describe the university host. Language candidates
    still require separate database-inclusive measurements on the production host.
    """
    started = time.perf_counter()
    predictor = SavedWordPredictor.load(
        settings.root / "serving-candidate/serving.json", torch.device("cpu")
    )
    report = {
        "load_seconds": time.perf_counter() - started,
        "parameters": sum(
            parameter.numel() for parameter in predictor.model.parameters()
        ),
        "language": predictor.model.settings.features.language != "none",
    }

    # Exercise named and unseen masks through the public word interface without a database.
    timings = []
    if not report["language"]:
        cases = [
            RuleCase.model_validate(case)
            for case in json.loads((settings.root / "data/inputs.json").read_text())[
                "cases"
            ]
        ]
        rules = [case.constraints for case in cases if case.stage == "test"]
        rules.extend(
            [
                EdgeConstraints(available_lexical_fields=frozenset()),
                EdgeConstraints(available_pos=frozenset()),
            ]
        )
        words = list(predictor.word_ids)[:512]
        async with AsyncSession() as session:
            for constraints in rules:
                bound = await predictor.bind_target(words[-1], session, constraints)
                for _ in range(3):
                    started = time.perf_counter()
                    result = await bound(words)
                    timings.append((time.perf_counter() - started) * 1000)
                    if len(result) != len(words) or any(
                        not math.isfinite(value.distance) for value in result.values()
                    ):
                        raise ValueError(
                            "Packaged predictor returned missing or nonfinite distances."
                        )
        report.update(
            batch_words=len(words),
            mean_batch_ms=sum(timings) / len(timings),
            maximum_batch_ms=max(timings),
        )
    report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (settings.root / "serving-check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def write_report(root: Path) -> None:
    """Condense finished stages and link plots without presenting partial results as final."""
    from search_agent.search.deep_learn.evaluation.reporting import markdown_table

    lines = [
        "# General-model experiment round",
        "All candidates use shared unrestricted background features and/or exact rule-filtered local features. No candidate requires a configuration-specific reference table.",
    ]
    for title, directory in (
        ("Screen prediction errors", "screen-predictions"),
        ("Screen searches", "screen-routes"),
        ("Confirmation prediction errors", "validation-predictions"),
        ("Confirmation searches and actual Collide", "validation-routes"),
        ("Final prediction assessment", "final-predictions"),
        ("Final searches", "final-routes"),
        ("Fresh-target searches", "fresh-routes"),
    ):
        path = root / directory / "summary.csv"
        if path.exists():
            lines.extend(
                [
                    f"## {title}",
                    markdown_table(pl.read_csv(path)),
                    f"[Detailed files]({directory}/)",
                ]
            )
            if (path.parent / "prediction-spread.png").exists():
                lines.append(
                    f"![Mean and 10–90% prediction spread]({directory}/prediction-spread.png)"
                )
            if (path.parent / "search-comparison.png").exists():
                lines.append(
                    f"![Search success and CPU cost]({directory}/search-comparison.png)"
                )
    lines.extend(
        [
            "## Interpretation",
            "Validation selected feature/model families. Final rules and fresh targets were used only after freezing that list. Latency uses the university CPU and memory edges. It excludes PostgreSQL and HTTP. Production ARM checks remain required before deployment.",
            "The route engine is the production GeneralizedShortestPathSearch, with a path-cost ceiling above its expansion budget. Actual Collide queries are labelled by exact minimum combined distance to any common outgoing descendant. Failed bounded searches do not prove unreachability.",
        ]
    )
    (root / "REPORT.md").write_text("\n\n".join(lines) + "\n")


def launch(settings: RoundSettings) -> None:
    """Prepare data, screen, confirm independent seeds and freeze a final assessment."""
    root = settings.root
    root.mkdir(parents=True, exist_ok=True)
    # Isolated worker modes operate on existing recipes or packaged assets.
    if settings.mode == "serve-check":
        asyncio.run(check_serving(settings))
        return
    if settings.mode == "fit":
        if settings.trial is None:
            raise ValueError("Fit mode requires --trial.")
        fit(FitRecipe.model_validate_json(settings.trial.read_text()))
        return
    # Freeze data budgets and prepare shared inputs before any candidate is fitted.
    freeze_json(
        root / "round-settings.json",
        json.dumps(
            settings.model_dump(mode="json", exclude={"mode", "trial"}), indent=2
        ),
    )
    data = RouteDataSettings(
        graph_dir=settings.inputs / "resources/graph",
        embeddings=settings.inputs / "resources/vertex_embeddings.npy",
        background_dir=settings.inputs / "data",
        output_dir=root / "data",
        goals=settings.goals,
        rows_per_goal=settings.rows_per_goal,
        landmarks=settings.landmarks,
        seed=settings.seed,
    )
    generate(data)
    if settings.mode == "prepare":
        return
    # Screening selects promising feature/model families using validation results.
    plan = recipes(settings)
    freeze_json(
        root / "screening-plan.json",
        json.dumps([recipe.model_dump(mode="json") for recipe in plan], indent=2),
    )
    candidates = [execute(recipe, root) for recipe in plan]
    prediction_report(candidates, root, 1, root / "screen-predictions")
    screen = route_report(
        candidates,
        root,
        data.graph_dir,
        data.embeddings,
        1,
        root / "screen-routes",
        128,
    )
    shortlist = rank_routes(screen)[:2]
    freeze_json(root / "validation-selection.json", json.dumps(shortlist, indent=2))
    write_report(root)

    # Confirm the selected recipes with two predeclared seeds, without reading final rules.
    confirmation = []
    for name in shortlist:
        original = next(
            recipe for recipe in plan if recipe.settings.output_dir.name == name
        )
        for seed in (42, 84):
            recipe = original.model_copy(
                update={
                    "settings": original.settings.model_copy(
                        update={
                            "training": original.settings.training.model_copy(
                                update={
                                    "epochs": settings.confirmation_epochs,
                                    "patience": 6,
                                    "seed": seed,
                                }
                            ),
                            "output_dir": root / "confirmation" / f"{name}-seed{seed}",
                        }
                    )
                }
            )
            confirmation.append(execute(recipe, root))
    prediction_report(confirmation, root, 1, root / "validation-predictions")
    validation = route_report(
        confirmation,
        root,
        data.graph_dir,
        data.embeddings,
        1,
        root / "validation-routes",
        500,
        ("regular", "collide"),
    )
    # Freeze a fixed-seed winner before reading final-test rules or targets.
    order = rank_routes(validation)
    seed42 = [
        candidate
        for candidate in confirmation
        if candidate.directory.name.endswith("seed42")
    ]
    winner = next(
        candidate
        for name in order
        for candidate in seed42
        if candidate.directory.name == name
    )
    freeze_json(
        root / "final-selection.json",
        json.dumps(
            {
                "candidate": winner.model_dump(mode="json"),
                "selection": "Validation searches, fixed seed 42. The other seed estimates fitting variability.",
            },
            indent=2,
        ),
    )
    write_report(root)

    # Final targets are independent of every target used to fit or select a model.
    cases = [
        RuleCase.model_validate(case)
        for case in json.loads((root / "data/inputs.json").read_text())["cases"]
    ]
    selected = [case for case in cases if case.stage == "test" or case.identifier < 8]
    fresh_cases = [
        case.model_copy(
            update={
                "identifier": index,
                "stage": "test",
                "target_count": settings.fresh_goals,
            }
        )
        for index, case in enumerate(selected)
    ]
    rules_path = root / "fresh-rules.json"
    freeze_json(
        rules_path,
        json.dumps([case.model_dump(mode="json") for case in fresh_cases], indent=2),
    )
    fresh_data = data.model_copy(
        update={
            "output_dir": root / "fresh-data",
            "goals": settings.fresh_goals,
            "rules_path": rules_path,
            "exclude_goals": root / "data/goals.npy",
            "seed": settings.seed + 1,
        }
    )
    generate(fresh_data)
    prediction_report(seed42, root, 2, root / "final-predictions", root / "fresh-data")
    route_report(
        seed42,
        root,
        data.graph_dir,
        data.embeddings,
        2,
        root / "final-routes",
        500,
        ("regular", "collide"),
    )
    route_report(
        seed42,
        root,
        data.graph_dir,
        data.embeddings,
        2,
        root / "fresh-routes",
        500,
        ("regular", "collide"),
        root / "fresh-data",
    )
    export_candidate(winner, settings)
    # A separate process measures loading without retaining training/evaluation memory.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "search_agent.search.deep_learn.experiments.round",
            "--mode",
            "serve-check",
            "--root",
            str(root),
            "--inputs",
            str(settings.inputs),
        ],
        check=True,
    )
    write_report(root)
    (root / "complete.json").write_text(
        json.dumps({"candidate": winner.directory.name})
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    launch(CliApp.run(RoundSettings))
