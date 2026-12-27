"""Run general-model preparation, controlled ablations and frozen final assessments.

Every neural candidate uses inputs defined for arbitrary masks. Validation holds
out targets and complete rule families. Only a frozen finalist list reaches final
rules and fresh target words. Each fit runs in a separate process.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

import polars as pl
import torch
from pydantic import Field, NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from search_agent.search.contracts import (
    CollideSearchPolicy,
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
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
    SourceCohort,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.search import (
    Candidate,
    load_candidate,
    prediction_report,
    route_report,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    GraphFeatureSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    DenseMLPSettings,
    EndpointAttentionSettings,
    EndpointMLPSettings,
    EndpointProjection,
    FeatureInputs,
    IQESettings,
    ModelSettings,
    ResidualMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.serving.config import (
    SavedFile,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.serving.predictor import (
    LearnedCostPredictor,
    ServingManifest,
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
from sqlalchemy.ext.asyncio import AsyncSession


class RoundSettings(BaseSettings):
    """Choose data, training and evaluation budgets for a controlled model comparison.

    Attributes:
        root: New experiment directory containing data, recipes, fits and reports.
        inputs: Original round containing corrected graph/vector resources and background indices.
        previous: Completed arbitrary-rule round supplying immutable tables and a teacher model.
        teacher: Frozen background-only graph model used for collecting search examples.
        baseline: Exact deployed language-model weights used for the matched control.
        mixed_rule_families: Number of additional randomly mixed training masks.
        heldout_rule_families: Distinct masks reserved separately for validation and final tests.
        traced_targets_per_rule: Targets per mask augmented with actual search candidates.
        mode: Run the complete round, prepare data, or measure a packaged
            candidate in a fresh process with serve-check.
        goals: Initial distinct goals, partitioned by target for all candidate fits.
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
    previous: Path
    baseline: Path
    teacher: Path
    mode: Literal["run", "prepare", "serve-check"] = "run"
    goals: int = Field(default=512, ge=3)
    rows_per_goal: int = Field(default=32, ge=8, multiple_of=8)
    landmarks: int = Field(default=32, ge=1)
    screening_epochs: PositiveInt = 24
    confirmation_epochs: PositiveInt = 64
    accelerator: Literal["cpu", "gpu"] = "gpu"
    seed: int = 4139
    mixed_rule_families: NonNegativeInt = 256
    heldout_rule_families: PositiveInt = 16
    traced_targets_per_rule: NonNegativeInt = 16


def recipes(settings: RoundSettings) -> list[FitRecipe]:
    """Declare controlled feature, architecture, objective and classical comparisons."""
    root = settings.root
    shared8 = GraphFeatureSettings(
        landmarks=min(8, settings.landmarks), filtered_local=False
    )
    shared32 = GraphFeatureSettings(landmarks=settings.landmarks, filtered_local=False)
    exact = GraphFeatureSettings(landmarks=settings.landmarks)
    hist8 = GraphFeatureSettings(
        landmarks=min(8, settings.landmarks),
        filtered_local=False,
        relation_histograms=True,
    )
    hist32 = GraphFeatureSettings(
        landmarks=settings.landmarks, filtered_local=False, relation_histograms=True
    )
    paths8 = GraphFeatureSettings(
        landmarks=min(8, settings.landmarks),
        filtered_local=False,
        witness_references=min(8, settings.landmarks),
    )
    paths32 = GraphFeatureSettings(
        landmarks=settings.landmarks,
        filtered_local=False,
        witness_references=min(8, settings.landmarks),
    )
    combined = GraphFeatureSettings(
        landmarks=settings.landmarks,
        filtered_local=False,
        relation_histograms=True,
        witness_references=min(8, settings.landmarks),
    )
    none = FeatureInputs(language=False)
    small = ResidualMLPSettings(features=none, width=128, blocks=1)
    wide = ResidualMLPSettings(features=none, width=256, blocks=2)
    configurations: list[
        tuple[str, GraphFeatureSettings | None, ModelSettings, str]
    ] = [
        ("res8", shared8, small, "Cheap background geometry."),
        ("res32", shared32, small, "Effect of additional references."),
        (
            "res32-small",
            shared32,
            ResidualMLPSettings(features=none, width=64, blocks=1),
            "Lower CPU cost.",
        ),
        ("res32-wide", shared32, wide, "More capacity on unchanged inputs."),
        ("res32-exact", exact, small, "Exact counts with query-local reuse."),
        (
            "res8-relations",
            hist8,
            small,
            "Label-sensitive features with eight references.",
        ),
        (
            "res32-relations",
            hist32,
            small,
            "Label-sensitive features with 32 references.",
        ),
        ("res32-relations-wide", hist32, wide, "Capacity on rule-sensitive inputs."),
        (
            "dense32-relations",
            hist32,
            DenseMLPSettings(features=none),
            "Dense network without residual blocks.",
        ),
        (
            "language-only",
            None,
            ResidualMLPSettings(width=128, blocks=1),
            "Retrained language control.",
        ),
        (
            "language-graph",
            hist32,
            ResidualMLPSettings(width=128, blocks=1),
            "Incremental value of language vectors.",
        ),
    ]
    configurations.extend(
        [
            (
                "res8-paths",
                paths8,
                small,
                "Rule-compatible path evidence with few references.",
            ),
            (
                "res32-paths",
                paths32,
                small,
                "Path evidence combined with broader background geometry.",
            ),
            (
                "res32-relations-paths",
                combined,
                small,
                "Combine local label signatures and legal path witnesses.",
            ),
            (
                "iqe-paths",
                combined,
                IQESettings(
                    graph_feature_setting=combined,
                    features=FeatureInputs(
                        language=False, graph_feature_count=combined.column_count
                    ),
                ),
                "Structured endpoint distances with rule-sensitive reference paths.",
            ),
        ]
    )
    # IQE comparisons share explicit per-word graph inputs and retain all rule masks.
    iqe_configurations: list[
        tuple[str, GraphFeatureSettings, Literal["sum", "maxmean"], int, bool]
    ] = [
        ("iqe32", shared32, "maxmean", 128, False),
        ("iqe32-sum", shared32, "sum", 128, False),
        ("iqe32-wide", shared32, "maxmean", 256, False),
        ("iqe32-relations", hist32, "maxmean", 128, False),
        ("iqe32-relations-sum", hist32, "sum", 128, False),
        ("iqe-language", hist32, "maxmean", 128, True),
    ]
    for name, feature_settings, reduction, latent, language in iqe_configurations:
        configurations.append(
            (
                name,
                feature_settings,
                IQESettings(
                    graph_feature_setting=feature_settings,
                    features=FeatureInputs(
                        language=language,
                        graph_feature_count=feature_settings.column_count,
                    ),
                    latent_width=latent,
                    reduction=reduction,
                ),
                "Test structured asymmetric distance on matched general inputs.",
            )
        )
    for name, architecture in [
        ("endpoint-relations", EndpointMLPSettings),
        ("attention-relations", EndpointAttentionSettings),
    ]:
        configurations.append(
            (
                name,
                hist32,
                architecture(
                    graph_feature_setting=hist32,
                    features=FeatureInputs(
                        language=False, graph_feature_count=hist32.column_count
                    ),
                    endpoint=EndpointProjection(width=64, include_graph=True),
                    width=128,
                    include_pair_features=False,
                ),
                "Per-word representation control without pair-dependent distance inputs.",
            )
        )

    graph_revision = sha256_file(settings.inputs / "resources/graph/edges.parquet")
    embedding_revision = sha256_file(
        settings.inputs / "resources/vertex_embeddings.npy"
    )
    result = []
    for name, feature_settings, model, hypothesis in configurations:
        data = DataSettings(
            path=root / "data/training/dataset.pt",
            examples_path=root / "data/training/examples.pt",
            structural_path=root / "data/training" / feature_settings.dataset_filename
            if feature_settings
            else None,
            graph_revision=graph_revision,
            embeddings_revision=embedding_revision,
            split_seed=settings.seed,
            validation_fraction=0.125,
            test_fraction=0.125,
            batch_size=1024,
        )
        model = model.model_copy(
            update={
                "features": model.features.model_copy(
                    update={
                        "graph_feature_count": feature_settings.column_count
                        if feature_settings
                        else 0
                    }
                )
            }
        )
        result.append(
            FitRecipe(
                hypothesis=hypothesis,
                features=feature_settings,
                settings=ExperimentSettings(
                    data=data,
                    model=model,
                    objective=ObjectiveSettings(balance_reachability=True),
                    training=TrainingSettings(
                        epochs=settings.screening_epochs,
                        patience=5,
                        learning_rate=3e-4,
                        accelerator=settings.accelerator,
                        seed=42,
                    ),
                    output_dir=root / "screening" / name,
                ),
            )
        )

    # Match row budgets so search-derived examples are not confounded by more updates.
    reference = next(
        recipe
        for recipe in result
        if recipe.settings.output_dir.name == "res32-relations"
    )
    rows = json.loads((root / "data/training/ready.json").read_text())["rows"]
    for suffix, cohorts in (
        ("matched-all", None),
        (
            "matched-no-search",
            tuple(
                kind for kind in SourceCohort if kind != SourceCohort.SEARCH_FRONTIER
            ),
        ),
    ):
        neural = reference.settings
        assert isinstance(neural, ExperimentSettings)
        result.append(
            reference.model_copy(
                update={
                    "hypothesis": "Matched-volume source-sampling comparison.",
                    "settings": neural.model_copy(
                        update={
                            "output_dir": root / "screening" / suffix,
                            "data": neural.data.model_copy(
                                update={
                                    "max_training_rows": rows // 2,
                                    "training_cohorts": cohorts,
                                }
                            ),
                        }
                    ),
                }
            )
        )
    neural = reference.settings
    assert isinstance(neural, ExperimentSettings)
    result.append(
        reference.model_copy(
            update={
                "hypothesis": "Emphasize rare long distances.",
                "settings": neural.model_copy(
                    update={
                        "output_dir": root / "screening/cost-balanced",
                        "objective": ObjectiveSettings(balance_costs=True),
                    }
                ),
            }
        )
    )

    # Classical regressors use the same labels, target partitions and general feature files.
    classical_configurations: list[
        tuple[
            str,
            GraphFeatureSettings,
            Literal["boosting", "extra_trees", "ridge"],
            Literal["absolute_error", "squared_error"],
            int,
            bool,
            float,
        ]
    ] = [
        ("boost8", shared8, "boosting", "squared_error", 31, False, 10),
        ("boost32", shared32, "boosting", "squared_error", 31, False, 10),
        ("boost-relations", hist32, "boosting", "squared_error", 31, False, 10),
        ("boost-relations-wide", hist32, "boosting", "squared_error", 63, False, 10),
        ("boost-relations-mae", hist32, "boosting", "absolute_error", 31, False, 10),
        ("boost-language", hist32, "boosting", "squared_error", 31, True, 10),
        ("extra-trees", hist32, "extra_trees", "squared_error", 31, False, 10),
        ("ridge10", hist32, "ridge", "squared_error", 31, False, 10),
        ("ridge100", hist32, "ridge", "squared_error", 31, False, 100),
    ]
    classical_configurations.extend(
        [
            ("boost-paths", paths32, "boosting", "squared_error", 31, False, 10),
            (
                "boost-relations-paths",
                combined,
                "boosting",
                "squared_error",
                63,
                False,
                10,
            ),
        ]
    )
    for (
        name,
        feature_settings,
        family,
        loss,
        leaves,
        language,
        alpha,
    ) in classical_configurations:
        data = neural.data.model_copy(
            update={
                "structural_path": root
                / "data/training"
                / feature_settings.dataset_filename
            }
        )
        result.append(
            FitRecipe(
                hypothesis="Classical baseline on the same general data.",
                features=feature_settings,
                settings=TreeSettings(
                    data=data,
                    output_dir=root / "screening" / name,
                    family=family,
                    loss=loss,
                    leaves=leaves,
                    language=language,
                    ridge_alpha=alpha,
                    iterations=300,
                ),
            )
        )
    return result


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
                "search_agent.search.generalised_search.scoring.heuristic.learned.training.fit",
                "--recipe",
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


def rank_routes(frame: pl.DataFrame, allowed: list[str]) -> list[str]:
    """Rank fitted candidates by equal-rule success, path excess and CPU latency."""
    return (
        frame.filter(pl.col("model").is_in(allowed))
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


def export_candidate(
    candidate: Candidate,
    settings: RoundSettings,
    policies: SearchPolicies,
    output: Path,
) -> None:
    """Package one fixed-seed candidate with general assets, never a rule catalogue."""
    # Package one network with the word mapping and shared tables it consumes.
    output.mkdir(parents=True, exist_ok=True)
    model_filename = "model" + candidate.weights.suffix
    shutil.copyfile(candidate.directory / candidate.weights, output / model_filename)
    shutil.copyfile(
        settings.inputs / "resources/graph/nodes.parquet",
        output / "nodes.parquet",
    )
    shutil.copyfile(
        settings.inputs / "resources/graph/graph.json", output / "graph.json"
    )
    tables = output / "tables"
    if not tables.exists():
        shutil.copytree(
            settings.root / "data/tables",
            tables,
            copy_function=os.link,
            ignore=shutil.ignore_patterns(
                *(
                    ["relations"]
                    if not (
                        candidate.features and candidate.features.relation_histograms
                    )
                    else []
                ),
                *(
                    ["paths"]
                    if not (
                        candidate.features and candidate.features.witness_references
                    )
                    else []
                ),
            ),
        )
    # Fingerprint numerical assets so serving detects changed or incomplete downloads.
    files = tuple(
        SavedFile(path=path.relative_to(output), sha256=sha256_file(path))
        for path in sorted(tables.rglob("*"))
        if path.suffix in {".npy", ".npz", ".json"}
    )
    manifest = ServingManifest(
        model=SavedFile(
            path=Path(model_filename), sha256=sha256_file(output / model_filename)
        ),
        nodes=SavedFile(
            path=Path("nodes.parquet"), sha256=sha256_file(output / "nodes.parquet")
        ),
        tables=files,
        features=candidate.features,
        search=policies,
    )
    (output / "serving.json").write_text(manifest.model_dump_json(indent=2))
    for filename in ("config.json", "identity.json"):
        shutil.copyfile(candidate.directory / filename, output / filename)
    (output / "inference.json").write_text(
        candidate.model_copy(update={"search": policies}).model_dump_json(indent=2)
    )


async def check_serving(settings: RoundSettings) -> None:
    """Measure a complete reload and public graph-only prediction path in a fresh process.

    This check validates checksummed packaged assets and arbitrary rule acceptance.
    CPU and resident-memory results describe the Linux university host. Language candidates
    still require separate database-inclusive measurements on the production host.
    """
    started = time.perf_counter()
    predictor = LearnedCostPredictor.load(
        settings.root / "serving-candidate/serving.json", torch.device("cpu")
    )
    report = {
        "load_seconds": time.perf_counter() - started,
        "parameters": predictor.model.parameter_count,
        "language": predictor.model.features.language,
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
            LinkLookupConstraints.from_rules(base, direction)
            for base in (
                EdgeConstraints(available_lexical_fields=frozenset()),
                EdgeConstraints(available_pos=frozenset()),
            )
            for direction in EdgeDirection
        )
        words = list(predictor.feature_lookup.word_ids)[:512]
        async with AsyncSession() as session:
            for constraints in rules:
                bound = await predictor.bind_target(words[-1], session, constraints)
                for _ in range(3):
                    started = time.perf_counter()
                    result = await bound(words)
                    timings.append((time.perf_counter() - started) * 1000)
                    if len(result) != len(words) or any(
                        not math.isfinite(value.cost) for value in result.values()
                    ):
                        raise ValueError(
                            "Packaged predictor returned missing or nonfinite distances."
                        )
        report.update(
            batch_words=len(words),
            mean_batch_ms=sum(timings) / len(timings),
            maximum_batch_ms=max(timings),
        )
    # Linux resets this program's RSS high-water mark at exec. getrusage can retain
    # the much larger peak inherited from the process that launched this check.
    process_status = dict(
        line.split(":", 1)
        for line in Path("/proc/self/status").read_text().splitlines()
    )
    report["peak_rss_mib"] = int(process_status["VmHWM"].split()[0]) / 1024
    (settings.root / "serving-check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def write_report(root: Path) -> None:
    """Condense finished stages and link plots without presenting partial results as final."""
    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.reporting import (
        markdown_table,
    )

    lines = [
        "# General-model experiment round",
        "All candidates use shared unrestricted background features and/or exact rule-filtered local features. No candidate requires a configuration-specific reference table.",
    ]
    for title, directory in (
        ("Engine audit against deployed weights and exact distances", "engine-audit"),
        ("Screen prediction errors", "screen-predictions"),
        ("Screen searches", "screen-routes"),
        ("Confirmation prediction errors", "validation-predictions"),
        ("Confirmation searches and actual Collide", "validation-routes"),
        ("Final prediction assessment", "final-predictions"),
        ("Final searches", "final-routes"),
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
            "## Search settings and production checks",
            "[Policy comparisons](policy-comparison.csv) retain validation results for all search settings. [Frozen choices](validation-selection.json) specify the regular and Collide policies confirmed with two fitting seeds. [Production queries](production-cases.json) are selected from validation labels, independently of solved or failed outcomes. The three seed-42 bundles are in production-candidates/.",
            "## Interpretation",
            "Validation selected feature/model families and search settings. Final rules and held-out targets were used only after freezing that list. Latency uses the university CPU and memory edges. It excludes PostgreSQL and HTTP. Production ARM checks remain required before deployment.",
            "The route engine is the production RegularSearch and CollideSearch implementations, with a path-cost ceiling above its expansion budget. Actual Collide queries are labelled by exact minimum combined distance to any common outgoing descendant. Failed bounded searches do not prove unreachability.",
        ]
    )
    (root / "REPORT.md").write_text("\n\n".join(lines) + "\n")


def controls(
    settings: RoundSettings, reference: Candidate, stage: str
) -> list[Candidate]:
    """Prepare immutable deployed/previous-model controls with the assessment's target split."""
    result = []
    declarations: tuple[
        tuple[
            str, Path, GraphFeatureSettings | None, bool, Literal["zero", "unavailable"]
        ],
        ...,
    ] = (
        ("deployed", settings.baseline, None, True, "unavailable"),
        (
            "previous-graph",
            settings.teacher,
            GraphFeatureSettings(landmarks=settings.landmarks, filtered_local=False),
            False,
            "zero",
        ),
    )
    for name, source, feature_settings, language, missing in declarations:
        directory = settings.root / "controls" / stage / name
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "candidate_model.pt"
        shutil.copyfile(source, target)
        shutil.copyfile(
            reference.directory / "split_indices.pt", directory / "split_indices.pt"
        )
        candidate = Candidate(
            directory=directory,
            features=feature_settings,
            language=language,
            control=True,
            missing_language_vectors=missing,
        )
        (directory / "inference.json").write_text(candidate.model_dump_json(indent=2))
        freeze_json(
            directory / "provenance.json",
            json.dumps(
                {"source": str(source), "sha256": sha256_file(source)}, indent=2
            ),
        )
        result.append(candidate)
    return result


def assess(
    candidates: list[Candidate],
    settings: RoundSettings,
    partition: int,
    output: str,
    budget: int,
    mode: str,
    search_policies: SearchPolicies,
    case_limit: int | None = None,
    fresh: Path | None = None,
) -> pl.DataFrame:
    """Run one fixed policy comparison and save its checked settings beside query evidence."""
    directory = settings.root / output
    directory.mkdir(parents=True, exist_ok=True)
    freeze_json(
        directory / "search-policies.json", search_policies.model_dump_json(indent=2)
    )
    configured = [
        candidate.model_copy(update={"search": search_policies})
        for candidate in candidates
    ]
    return route_report(
        configured,
        settings.root,
        settings.inputs / "resources/graph",
        settings.inputs / "resources/vertex_embeddings.npy",
        partition,
        directory,
        budget,
        (mode,),
        fresh,
        case_limit,
        query_counts=(3, 3, 2) if case_limit else (8, 8, 4),
    )


def launch(settings: RoundSettings) -> None:
    """Audit the engine, generate broad data, fit, tune policies and freeze final assessment."""
    root = settings.root
    root.mkdir(parents=True, exist_ok=True)
    if settings.mode == "serve-check":
        asyncio.run(check_serving(settings))
        return
    freeze_json(
        root / "round-settings.json",
        settings.model_dump_json(exclude={"mode"}, indent=2),
    )

    # The oracle and exact deployed weights use the same old validation cases before expensive work.
    previous_reference = load_candidate(settings.teacher.parent)
    audit_controls = controls(settings, previous_reference, "audit")
    audit = route_report(
        audit_controls,
        settings.previous,
        settings.inputs / "resources/graph",
        settings.inputs / "resources/vertex_embeddings.npy",
        1,
        root / "engine-audit",
        128,
        ("regular",),
        case_limit=8,
        include_oracle=True,
    )
    oracle = audit.filter(pl.col("model") == "exact-cost-oracle")[
        "success_rate"
    ].to_numpy()
    if not len(oracle) or oracle.mean() < 0.95:
        raise ValueError(
            "Exact-distance oracle failed the engine audit. Inspect query evidence before fitting."
        )

    # A worker releases graph-generation memory before large training tensors are loaded.
    data = RouteDataSettings(
        graph_dir=settings.inputs / "resources/graph",
        embeddings=settings.inputs / "resources/vertex_embeddings.npy",
        background_dir=settings.inputs / "data",
        output_dir=root / "data",
        shared_tables=settings.previous / "data/tables",
        goals=settings.goals,
        rows_per_goal=settings.rows_per_goal,
        landmarks=settings.landmarks,
        mixed_training_families=settings.mixed_rule_families,
        heldout_families=settings.heldout_rule_families,
        teacher_model=settings.teacher,
        traced_targets_per_rule=settings.traced_targets_per_rule,
        include_relation_histograms=True,
        include_path_witnesses=True,
        exclude_goals=settings.previous / "data/goals.npy",
        seed=settings.seed,
    )
    with (root / "preparation.log").open("a") as stream:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples",
                *CliApp.serialize(data),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if settings.mode == "prepare":
        return

    # Independent fit failures remain visible and do not cancel unrelated model families.
    plan = recipes(settings)
    freeze_json(
        root / "screening-plan.json",
        json.dumps([recipe.model_dump(mode="json") for recipe in plan], indent=2),
    )
    fitted = []
    for recipe in plan:
        try:
            fitted.append(execute(recipe, root))
        except subprocess.CalledProcessError:
            print(
                f"Fit failed: {recipe.settings.output_dir.name}. See its log and fit-status.jsonl.",
                flush=True,
            )
    if len(fitted) < 4:
        raise RuntimeError(
            "Too few successful independent fits for a meaningful comparison."
        )
    baseline = controls(settings, fitted[0], "broad")
    prediction_report(fitted, root, 1, root / "screen-predictions")
    screen = assess(
        fitted + baseline,
        settings,
        1,
        "screen-routes",
        128,
        "regular",
        SearchPolicies(),
        12,
    )
    ranked = rank_routes(screen, [candidate.directory.name for candidate in fitted])
    families, selected_names = set(), []
    for name in ranked:
        recipe = next(
            recipe for recipe in plan if recipe.settings.output_dir.name == name
        )
        family = (
            recipe.settings.family
            if isinstance(recipe.settings, TreeSettings)
            else recipe.settings.model.architecture
        )
        if family not in families:
            families.add(family)
            selected_names.append(name)
    for name in ranked:
        if name not in selected_names and len(selected_names) < 8:
            selected_names.append(name)
    selected = [
        candidate for candidate in fitted if candidate.directory.name in selected_names
    ]
    freeze_json(root / "screen-selection.json", json.dumps(selected_names, indent=2))
    write_report(root)

    # Search-policy calibration uses validation only. Both objectives use the same model.
    regular_policies = [
        SearchPolicy(heuristic_weight=weight) for weight in (0.5, 1, 3, 8)
    ]
    regular_policies.append(SearchPolicy(heuristic_weight=3, unreachable_penalty=3))
    regular_policies.append(SearchPolicy(ordering="greedy"))
    collide_policies = [
        CollideSearchPolicy(heuristic_weight=weight, alternate_lanes=balance)
        for weight in (0.25, 1)
        for balance in (False, True)
    ]
    collide_policies.extend(
        CollideSearchPolicy(ordering="uniform_cost", alternate_lanes=balance)
        for balance in (False, True)
    )
    policy_results = []
    # Construct each objective's checked settings at declaration, with no field-name conversion.
    policy_trials = [
        ("regular", index, SearchPolicies(regular=policy))
        for index, policy in enumerate(regular_policies)
    ] + [
        ("collide", index, SearchPolicies(collide=policy))
        for index, policy in enumerate(collide_policies)
    ]
    for mode, index, search_policies in policy_trials:
        frame = assess(
            selected + baseline,
            settings,
            1,
            f"policy-{mode}-{index}",
            500,
            mode,
            search_policies,
            16,
        )
        policy_results.append(frame.with_columns(pl.lit(index).alias("policy")))
    combined = pl.concat(policy_results, how="diagonal_relaxed")
    combined.write_csv(root / "policy-comparison.csv")
    choices: dict[str, SearchPolicies] = {}
    scores = []
    for candidate in selected:
        name = candidate.directory.name
        chosen = {}
        values = []
        for mode, policies in (
            ("regular", regular_policies),
            ("collide", collide_policies),
        ):
            rows = (
                combined.filter((pl.col("model") == name) & (pl.col("mode") == mode))
                .group_by("policy")
                .agg(
                    pl.col("success_rate").mean(),
                    pl.col("extra_moves").mean(),
                    pl.col("p95_ms").mean(),
                )
                .sort(
                    ["success_rate", "extra_moves", "p95_ms"],
                    descending=[True, False, False],
                )
            )
            best = rows.row(0, named=True)
            chosen[mode] = policies[best["policy"]]
            values.append(best["success_rate"])
        choices[name] = SearchPolicies.model_validate(chosen)
        scores.append((sum(values) / len(values), name))
    scores.sort(reverse=True)
    finalists = [
        next(recipe for recipe in plan if recipe.settings.output_dir.name == name)
        for _, name in scores[:3]
    ]
    freeze_json(
        root / "validation-selection.json",
        json.dumps(
            {
                recipe.settings.output_dir.name: choices[
                    recipe.settings.output_dir.name
                ].model_dump(mode="json")
                for recipe in finalists
            },
            indent=2,
        ),
    )

    # Confirm the complete selected recipe, including fixed policies, with independent seeds.
    confirmation = []
    final_policies = {}
    for original in finalists:
        name = original.settings.output_dir.name
        for seed in (42, 84):
            recipe = original.confirmation(
                root / "confirmation" / f"{name}-seed{seed}",
                seed,
                settings.confirmation_epochs,
            )
            candidate = execute(recipe, root)
            candidate = candidate.model_copy(update={"search": choices[name]})
            confirmation.append(candidate)
            final_policies[candidate.directory.name] = choices[name]
    prediction_report(confirmation, root, 1, root / "validation-predictions")
    validation = route_report(
        confirmation + baseline,
        root,
        data.graph_dir,
        data.embeddings,
        1,
        root / "validation-routes",
        500,
        ("regular", "collide"),
    )
    validation.write_csv(root / "validation-searches.csv")
    order = rank_routes(
        validation,
        [
            candidate.directory.name
            for candidate in confirmation
            if candidate.directory.name.endswith("seed42")
        ],
    )
    winner = next(
        candidate for candidate in confirmation if candidate.directory.name == order[0]
    )
    winner_policies = final_policies[winner.directory.name]
    freeze_json(
        root / "final-selection.json",
        json.dumps(
            {
                "candidate": winner.model_dump(mode="json"),
                "policies": winner_policies.model_dump(mode="json"),
            },
            indent=2,
        ),
    )

    # Final rules/targets are assessed after selection. Baselines remain fixed controls.
    seed42 = [
        candidate
        for candidate in confirmation
        if candidate.directory.name.endswith("seed42")
    ]
    prediction_report(seed42, root, 2, root / "final-predictions")
    route_report(
        seed42 + baseline,
        root,
        data.graph_dir,
        data.embeddings,
        2,
        root / "final-routes",
        500,
        ("regular", "collide"),
    )
    export_candidate(winner, settings, winner_policies, root / "serving-candidate")
    # Production cases are selected from validation labels, independently of solved/failed outcomes.
    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.production import (
        ProductionCase,
    )

    nodes = (
        pl.read_parquet(data.graph_dir / "nodes.parquet")
        .sort("node_id")["word"]
        .to_list()
    )
    rule_cases = {
        case.identifier: case
        for case in [
            RuleCase.model_validate(case)
            for case in json.loads((root / "data/inputs.json").read_text())["cases"]
        ]
    }
    queries = pl.read_parquet(root / "validation-routes/queries.parquet").filter(
        pl.col("model") == seed42[0].directory.name
    )
    outgoing_cases = [
        identifier
        for identifier, case in rule_cases.items()
        if case.constraints.edge_direction is EdgeDirection.OUTGOING
    ]
    queries = queries.filter(pl.col("case").is_in(outgoing_cases))
    arm_cases = []
    for mode in ("regular", "collide"):
        population = queries.filter(pl.col("mode") == mode)
        for condition, count in (
            (pl.col("exact").is_between(0, 3), 6),
            (pl.col("exact") > 3, 6),
            (pl.col("exact") < 0, 2),
        ):
            rows = population.filter(condition).sample(
                n=min(count, population.filter(condition).height), seed=settings.seed
            )
            for row in rows.iter_rows(named=True):
                arm_cases.append(
                    ProductionCase(
                        start=nodes[row["source"]],
                        target=nodes[row["target"]],
                        mode=mode,
                        constraints=rule_cases[row["case"]].constraints,
                        exact=row["exact"],
                    ).model_dump(mode="json")
                )
    freeze_json(root / "production-cases.json", json.dumps(arm_cases, indent=2))
    for candidate in seed42:
        export_candidate(
            candidate,
            settings,
            final_policies[candidate.directory.name],
            root / "production-candidates" / candidate.directory.name,
        )
    (root / "production-candidates.json").write_text(
        json.dumps([candidate.directory.name for candidate in seed42], indent=2)
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "search_agent.search.generalised_search.scoring.heuristic.learned.experiments.round",
            *CliApp.serialize(settings.model_copy(update={"mode": "serve-check"})),
        ],
        check=True,
    )
    write_report(root)
    (root / "complete.json").write_text(
        json.dumps({"candidate": winner.directory.name, "production_deployed": False})
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    launch(CliApp.run(RoundSettings))
