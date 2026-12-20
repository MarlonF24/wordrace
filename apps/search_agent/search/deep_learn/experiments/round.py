"""Execute a resumable profile experiment round and freeze selection before final tests.

Model fitting uses the existing subprocess queue. profile_plans defines its
matched hypotheses. Profile_evaluation produces prediction/search diagnostics.
Separate source-held-out and rule-held-out follow-ups assess other questions
without changing the primary selection.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import polars as pl
import torch
from pydantic_settings import CliApp

from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.data.loaders import split_indices
from search_agent.search.deep_learn.evaluation.assessment import (
    bootstrap_distance_comparison,
    bootstrap_search_comparison,
    choose_cases,
    prediction_diagnostics,
    rank_routes,
    route_diagnostics,
)
from search_agent.search.deep_learn.evaluation.reporting import (
    plot_results,
    write_round_report,
)
from search_agent.search.deep_learn.experiments.queue import (
    ExperimentPlan,
    SuiteSettings,
    Trial,
    execute,
)
from search_agent.search.deep_learn.experiments.round_plan import (
    TRAINING_SEEDS,
    RoundSettings,
    freeze_json,
    screening_plan,
)
from search_agent.search.deep_learn.training.config import DataSettings
from search_agent.search.deep_learn.training.trees import TreeSettings


def run_plan(plan: ExperimentPlan) -> None:
    """Freeze a manifest and delegate resumption, logs and checkpoints to the existing queue."""
    manifest = plan.output_dir / "manifest.json"
    freeze_json(manifest, plan.model_dump_json(indent=2))
    execute(SuiteSettings(manifest=manifest))


def fit_tree_controls(settings: RoundSettings, shared: DataSettings) -> list[Path]:
    """Run eight/32-landmark tree controls plus a larger-tree capacity check in isolation."""
    directories = []
    for name, filename, leaves in (
        ("trees8", "structure8.pt", 31),
        ("trees32", "structure_full.pt", 31),
        ("trees32-wide", "structure_full.pt", 63),
    ):
        destination = settings.root / "trees" / name
        directories.append(destination)
        recipe = TreeSettings(
            data=shared.model_copy(
                update={"structural_path": settings.root / "data" / filename}
            ),
            output_dir=destination,
            leaves=leaves,
            iterations=settings.tree_iterations,
        )
        request = settings.root / "requests" / f"{name}.json"
        freeze_json(request, recipe.model_dump_json(indent=2))
        if (destination / "validation_metrics.json").exists():
            continue
        print("Fitting", name, flush=True)
        with request.with_suffix(".log").open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "search_agent.search.deep_learn.training.trees",
                    "--data",
                    recipe.data.model_dump_json(),
                    "--output-dir",
                    str(destination),
                    "--leaves",
                    str(leaves),
                    "--iterations",
                    str(settings.tree_iterations),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    return directories


def run_round(settings: RoundSettings) -> None:
    """Complete the fixed sequence, preserving selection decisions before test access."""
    root = settings.root
    reference_seed = TRAINING_SEEDS[0]
    reference_control = f"language-baseline-seed{reference_seed}"
    if not (root / "data/ready.json").exists():
        raise ValueError("Profile data preparation has not completed.")
    freeze_json(root / "round-settings.json", settings.model_dump_json(indent=2))
    # Fingerprint all importable learning code, including models and feature builders.
    # Experiment outputs and downloaded tensors are recorded through their own manifests.
    package_root = Path(__file__).parents[1]
    freeze_json(
        root / "training-code.json",
        json.dumps(
            {
                str(path.relative_to(package_root)): sha256_file(path)
                for path in sorted(package_root.rglob("*.py"))
                if not any(
                    part in {"runs", "artifacts", "__pycache__"}
                    for part in path.relative_to(package_root).parts
                )
            },
            indent=2,
        ),
    )
    # Reject graph/vector replacements before reusing saved indices or route measurements.
    inputs = json.loads((root / "data/inputs.json").read_text())
    for path, key in (
        (root / "resources/graph/wiktionary_nodes.parquet", "nodes_sha256"),
        (root / "resources/graph/wiktionary_edges.parquet", "edges_sha256"),
        (root / "resources/vertex_embeddings.npy", "embeddings_sha256"),
    ):
        if sha256_file(path) != inputs[key]:
            raise ValueError(f"Snapshot content changed: {path}")
    torch.set_num_threads(4)
    screening = screening_plan(settings)
    # Validate that both held-out partitions can supply every requested query cohort.
    shared = screening.trials[0].settings.data
    payload = torch.load(shared.path, weights_only=True, mmap=True)
    if shared.examples_path is None:
        raise ValueError("The profile round requires explicit endpoint metadata.")
    metadata = torch.load(shared.examples_path, weights_only=True)
    partitions = split_indices(
        payload["features"], shared, shared.split_seed, metadata["node_pairs"]
    )
    counts = []
    for partition, per_cohort in (
        (1, settings.validation_cases_per_cohort),
        (2, settings.test_cases_per_cohort),
    ):
        for profile_id, name in enumerate(metadata["profiles"]):
            cases = choose_cases(
                partitions[partition],
                metadata,
                payload["labels"],
                profile_id,
                per_cohort,
            )
            counts.append(
                {
                    "partition": "validation" if partition == 1 else "test",
                    "profile": name,
                    "cases_per_cohort": per_cohort,
                    "cases": len(cases),
                }
            )
    freeze_json(root / "benchmark-case-counts.json", json.dumps(counts, indent=2))
    del payload, metadata, partitions
    run_plan(screening)
    tree_dirs = fit_tree_controls(settings, screening.trials[0].settings.data)
    directories = [trial.settings.output_dir for trial in screening.trials] + tree_dirs
    prediction = prediction_diagnostics(directories, 1, root / "validation-predictions")
    bootstrap_distance_comparison(root / "validation-predictions", "language-baseline")
    routes = route_diagnostics(
        settings,
        directories,
        1,
        root / "validation-routes",
        settings.validation_cases_per_cohort,
    )
    bootstrap_search_comparison(
        routes,
        root / "validation-routes/paired_target_bootstrap.json",
        max(settings.route_budgets),
    )

    # Confirm the two best search families and the best distance family, plus the control.
    neural_names = [trial.name for trial in screening.trials]
    # Keep candidate ownership explicit. Display names never need to be parsed.
    policy_owners = {
        directory.name + suffix: directory.name
        for directory in directories
        for suffix in ("", "+reach")
    }
    policies = [
        policy for policy, owner in policy_owners.items() if owner in neural_names
    ]
    ranked = list(
        dict.fromkeys(
            policy_owners[name]
            for name in rank_routes(routes, policies, max(settings.route_budgets))
        )
    )
    best_distance = next(
        name for name in prediction["model"].to_list() if name in neural_names
    )
    families = list(dict.fromkeys([*ranked[:2], best_distance, "language-baseline"]))
    lookup = {trial.name: trial for trial in screening.trials}
    trials = []
    confirmation_policy_families: dict[str, str] = {}
    for family in families:
        for seed in TRAINING_SEEDS:
            original = lookup[family]
            name = f"{family}-seed{seed}"
            confirmation_policy_families[name] = family
            confirmation_policy_families[name + "+reach"] = family + "+reach"
            recipe = original.settings.model_copy(
                update={
                    "training": original.settings.training.model_copy(
                        update={"epochs": settings.confirmation_epochs, "seed": seed}
                    ),
                    "output_dir": root / "confirmation" / name,
                }
            )
            trials.append(
                Trial(
                    name=name,
                    hypothesis=original.hypothesis
                    + ". Confirmation using independent training seeds",
                    settings=recipe,
                )
            )
    confirmation = ExperimentPlan(
        description=f"Validation-shortlisted model families at seeds {TRAINING_SEEDS}. The test partition remains unused.",
        output_dir=root / "confirmation",
        trials=tuple(trials),
    )
    run_plan(confirmation)
    confirmed_dirs = [trial.settings.output_dir for trial in confirmation.trials]
    prediction_diagnostics(confirmed_dirs, 1, root / "confirmation-predictions")
    confirmed_routes = route_diagnostics(
        settings,
        confirmed_dirs,
        1,
        root / "confirmation-routes",
        settings.validation_cases_per_cohort,
    )

    # Aggregate both seeds through the recorded family of each scoring policy.
    family_rows = confirmed_routes.with_columns(
        pl.col("algorithm")
        .replace_strict(confirmation_policy_families, default=pl.col("algorithm"))
        .alias("algorithm")
    )
    family_policies = [
        policy for policy, owner in policy_owners.items() if owner in families
    ]
    chosen_policy = rank_routes(
        family_rows, family_policies, max(settings.route_budgets)
    )[0]
    chosen_family = policy_owners[chosen_policy]
    uses_reachability_penalty = chosen_policy != chosen_family
    chosen = root / "confirmation" / f"{chosen_family}-seed{reference_seed}"
    tree_names = {directory.name for directory in tree_dirs}
    tree_policy = rank_routes(
        routes,
        [policy for policy, owner in policy_owners.items() if owner in tree_names],
        max(settings.route_budgets),
    )[0]
    tree_winner = policy_owners[tree_policy]
    test_dirs = [
        root / "confirmation" / f"{family}-seed{reference_seed}" for family in families
    ]
    test_dirs += [
        root / "confirmation" / f"{chosen_family}-seed{TRAINING_SEEDS[1]}",
        root / "trees" / tree_winner,
    ]
    selection = {
        "primary_neural": chosen.name,
        "primary_route_algorithm": chosen.name
        + ("+reach" if uses_reachability_penalty else ""),
        "reachability_penalty": settings.reachability_penalty
        if uses_reachability_penalty
        else 0.0,
        "selection": f"Mean validation route success across profiles/cohorts and two training seeds, then extra moves and latency. Export the candidate with the fixed training seed {reference_seed}",
        "families": families,
        "test_candidates": [str(directory) for directory in test_dirs],
        "tree_candidate": tree_winner,
        "tree_route_algorithm": tree_policy,
    }
    freeze_json(root / "selection.json", json.dumps(selection, indent=2))
    final = root / "final-results"
    final.mkdir(exist_ok=True)
    for source, destination in (
        ("candidate_model.pt", "selected_model.pt"),
        ("checkpoints/best.ckpt", "selected_best.ckpt"),
        ("config.json", "selected_config.json"),
        ("identity.json", "selected_identity.json"),
    ):
        shutil.copy2(chosen / source, final / destination)
    test_prediction = prediction_diagnostics(test_dirs, 2, final / "test-predictions")
    bootstrap_distance_comparison(final / "test-predictions", reference_control)
    test_routes = route_diagnostics(
        settings, test_dirs, 2, final / "test-routes", settings.test_cases_per_cohort
    )
    bootstrap_search_comparison(
        test_routes,
        final / "test-routes/paired_target_bootstrap.json",
        max(settings.route_budgets),
    )
    plot_results(
        final,
        chosen.name,
        reference_control,
        test_routes,
        max(settings.route_budgets),
    )

    # Assess other generalization questions independently. Their scores cannot change selection.
    followups = []
    for split in ("source", "configuration"):
        for family in dict.fromkeys(["language-baseline", chosen_family]):
            original = lookup[family]
            name = f"{split}-{family}"
            recipe = original.settings.model_copy(
                update={
                    "data": original.settings.data.model_copy(
                        update={"split_by": split}
                    ),
                    "output_dir": root / "generalization" / name,
                }
            )
            followups.append(
                Trial(
                    name=name,
                    hypothesis=f"Independent {split}-held-out diagnostic: {original.hypothesis}",
                    settings=recipe,
                )
            )
    followup_plan = ExperimentPlan(
        description="Separate evaluations reserve starting words or game rules. Compare models within each partition and preserve the frozen primary selection.",
        output_dir=root / "generalization",
        trials=tuple(followups),
    )
    run_plan(followup_plan)

    # Render completed evidence separately from selection and training orchestration.
    write_round_report(
        root,
        chosen_family,
        reference_seed,
        test_prediction,
        test_routes,
        max(settings.route_budgets),
    )
    (root / "complete.json").write_text(
        json.dumps(
            {"finished_unix_seconds": time.time(), "selection": selection}, indent=2
        )
    )


if __name__ == "__main__":
    run_round(CliApp.run(RoundSettings))
