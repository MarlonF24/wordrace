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

from search_agent.search.deep_learn.experiments import (
    ExperimentPlan,
    SuiteSettings,
    Trial,
    execute,
)
from search_agent.search.deep_learn.profile_evaluation import (
    bootstrap_distance_comparison,
    bootstrap_search_comparison,
    choose_cases,
    markdown_table,
    plot_results,
    prediction_diagnostics,
    rank_routes,
    route_diagnostics,
)
from search_agent.search.deep_learn.profile_plans import (
    TRAINING_SEEDS,
    RoundSettings,
    freeze_json,
    screening_plan,
)
from search_agent.search.deep_learn.route_evaluation import summarize_routes
from search_agent.search.deep_learn.training import (
    DataSettings,
    sha256_file,
    split_indices,
)
from search_agent.search.deep_learn.tree_baseline import TreeSettings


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
                    "search_agent.search.deep_learn.tree_baseline",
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
    freeze_json(
        root / "training-code.json",
        json.dumps(
            {
                path.name: sha256_file(path)
                for path in sorted(Path(__file__).parent.glob("*.py"))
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
                    + "; independent training-seed confirmation",
                    settings=recipe,
                )
            )
    confirmation = ExperimentPlan(
        description=f"Validation-shortlisted model families at seeds {TRAINING_SEEDS}; test remains untouched.",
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
        "selection": f"Mean validation route success across profiles/cohorts and two training seeds, then path excess and latency; fixed seed {reference_seed} export",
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
        description="Separate source/rule-held-out diagnostics; do not compare partitions or alter the frozen primary selection.",
        output_dir=root / "generalization",
        trials=tuple(followups),
    )
    run_plan(followup_plan)

    # Produce a compact report linked to complete query-level and profile-level evidence.
    summary = (
        summarize_routes(test_routes)
        .filter(pl.col("budget") == max(settings.route_budgets))
        .group_by("algorithm")
        .agg(
            pl.col("success_rate").mean().alias("mean_profile_cohort_success"),
            pl.col("p95_ms").mean().alias("mean_profile_cohort_p95_ms"),
            pl.col("mean_extra_moves").mean().alias("mean_extra_moves"),
        )
        .sort("mean_profile_cohort_success", descending=True)
    )
    audit = json.loads((root / "data/ready.json").read_text())
    text = f"# Representative-profile experiment round\n\nSelected neural family: **{chosen_family}**, using the prespecified seed {reference_seed} artifact. Its route policy is **{selection['primary_route_algorithm']}**, with a maximum reachability penalty of {selection['reachability_penalty']} moves. Production weights were not replaced.\n\n## Data and scope\n\n{audit['rows']:,} rows, {audit['unique_sources']:,} distinct sources, {audit['unique_targets']:,} targets, eight named profiles. Endpoint IDs, graph/vector hashes and source cohorts are retained. The embedding encoder's original identity remains unrecorded.\n\nTargets have an incoming edge in the default definitions/base-form graph. Random-source results describe that sampling population, not measured human choices. Distance-stratified and neighbour cohorts are deliberately harder/different populations. All graph statistics and landmarks use each exact profile.\n\nThis round measures directed source-to-target navigation. Collide-named profiles apply collide POS restrictions; the two-outgoing-lane meeting objective is not evaluated.\n\n## Frozen final-test prediction results\n\n{markdown_table(test_prediction.select('model', 'mae', 'precision', 'recall', 'brier_score'))}\n\n## Bounded final-test searches\n\n{markdown_table(summary)}\n\nThe table averages profile/cohort statistics equally. Query timing includes CPU feature assembly, inference and queue work, excluding graph/model loading, database access and HTTP. The BFS control uses the same Python heap engine as learned candidates. The separately timed unrestricted igraph reference is in test-routes/summary.csv and is not subject to the Python expansion budget. No prediction-error improvement should be described as a production speedup.\n\n![Distance calibration and search success versus latency](comparison.png)\n\n## Evidence\n\n- ../selection.json: validation-only frozen candidates and selection rule.\n- ../screening and ../confirmation: complete recipes, status, logs and checkpoints.\n- test-predictions: saved predictions, errors by profile/cohort/distance, and paired target-bootstrap MAE differences.\n- test-routes: query-level outcomes, exact lengths, expansion counts and latency.\n- ../generalization: separate source-held-out and rule-held-out validation scores.\n- ../data/embedding_audit.json: exact vector reuse examples and norm diagnostics.\n\nThe final-test target groups were not used for fitting or selection. The graph itself is known across partitions; this does not establish transfer to a different dictionary graph. Source/rule-held-out follow-ups have different partitions and must be compared within their own split.\n"
    (final / "REPORT.md").write_text(text)
    shutil.copy2(root / "data/ready.json", final / "dataset_audit.json")
    shutil.copy2(root / "data/embedding_audit.json", final / "embedding_audit.json")
    (root / "complete.json").write_text(
        json.dumps(
            {"finished_unix_seconds": time.time(), "selection": selection}, indent=2
        )
    )


if __name__ == "__main__":
    run_round(CliApp.run(RoundSettings))
