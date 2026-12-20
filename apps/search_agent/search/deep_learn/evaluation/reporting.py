"""Render prediction/search comparisons as figures, tables and readable reports."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl

from search_agent.search.deep_learn.evaluation.routes import summarize_routes


def plot_results(
    final: Path, selected: str, control: str, routes: pl.DataFrame, budget: int
) -> None:
    """Save distance calibration and the success/latency trade-off as an exportable figure."""
    import matplotlib.pyplot as plt

    # Compare predicted and actual move counts, keeping observed-bin sample counts visible.
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    maximum = 0
    for name in dict.fromkeys((selected, control)):
        predictions = pl.read_parquet(final / "test-predictions" / f"{name}.parquet")
        grouped = (
            predictions.filter(pl.col("label") >= 0)
            .group_by("label")
            .agg(pl.col("prediction").mean(), pl.len().alias("count"))
            .sort("label")
        )
        maximum = max(maximum, grouped["label"].to_numpy().max())
        axes[0].plot(
            grouped["label"].to_numpy(),
            grouped["prediction"].to_numpy(),
            marker="o",
            label=name,
        )
        grouped.write_csv(final / f"{name}-calibration.csv")
    axes[0].plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
        color="grey",
        label="exact prediction",
    )
    axes[0].set(
        xlabel="Actual directed distance (moves)",
        ylabel="Mean predicted distance (moves)",
        title="Predicted versus exact distance. Counts per distance are in the CSV files.",
    )
    axes[0].legend(fontsize="small")

    # Plot overall query latency. Preserve equal-profile/cohort success weighting.
    summary = (
        summarize_routes(routes)
        .filter(pl.col("budget") == budget)
        .group_by("algorithm")
        .agg(
            pl.col("success_rate").mean().alias("success"),
            pl.col("p95_ms").mean().alias("latency"),
        )
    )
    for name, success, latency in summary.iter_rows():
        axes[1].scatter(latency, success * 100)
        axes[1].annotate(
            name,
            (latency, success * 100),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6,
        )
    axes[1].set(
        xlabel="Mean of profile/cohort p95 query times (ms)",
        ylabel="Mean reachable success rate (%)",
        title=f"Equal expansion budget: {budget}",
        xscale="log",
    )
    figure.savefig(final / "comparison.png", dpi=180)
    plt.close(figure)


def markdown_table(frame: pl.DataFrame) -> str:
    """Format the supplied column names and rows as a Markdown table."""
    values = [
        [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        for row in frame.iter_rows()
    ]
    return "\n".join(
        [
            "| " + " | ".join(frame.columns) + " |",
            "| " + " | ".join("---" for _ in frame.columns) + " |",
            *["| " + " | ".join(row) + " |" for row in values],
        ]
    )


def write_round_report(
    root: Path,
    selected_family: str,
    reference_seed: int,
    predictions: pl.DataFrame,
    routes: pl.DataFrame,
    budget: int,
) -> None:
    """Write a final-test report and preserve the matching dataset audits.

    Args:
        root: Completed round directory containing data, selection.json and final-results.
        selected_family: Neural family chosen using validation before reading test results.
        reference_seed: Prespecified training seed used for the exported artifact.
        predictions: Prediction metrics for the fixed final-test candidate list.
        routes: Query-level results under the same game rules and resource budgets.
        budget: Expansion limit selected for the report's search-success table.
    """
    final = root / "final-results"
    selection = json.loads((root / "selection.json").read_text())
    # Produce a compact report linked to complete query-level and profile-level evidence.
    summary = (
        summarize_routes(routes)
        .filter(pl.col("budget") == budget)
        .group_by("algorithm")
        .agg(
            pl.col("success_rate").mean().alias("mean_profile_cohort_success"),
            pl.col("p95_ms").mean().alias("mean_profile_cohort_p95_ms"),
            pl.col("mean_extra_moves").mean().alias("mean_extra_moves"),
        )
        .sort("mean_profile_cohort_success", descending=True)
    )
    audit = json.loads((root / "data/ready.json").read_text())
    text = f"""# Representative-profile experiment round

Selected neural family: **{selected_family}**, using the prespecified seed {reference_seed} artifact. Its route policy is **{selection["primary_route_algorithm"]}**, with a maximum reachability penalty of {selection["reachability_penalty"]} moves. Production weights were not replaced.

## Data and scope

{audit["rows"]:,} rows, {audit["unique_sources"]:,} distinct sources, {audit["unique_targets"]:,} targets, eight named profiles. Endpoint IDs, graph/vector hashes and source cohorts are retained. The embedding encoder's original identity remains unrecorded.

Targets have an incoming edge in the default definitions/base-form graph. Random-source results describe that sampling population, not measured human choices. Distance-stratified and neighbour cohorts are deliberately harder/different populations. All graph statistics and landmarks use each exact profile.

This round measures directed source-to-target navigation. Collide-named profiles apply collide POS restrictions. These searches follow one directed route rather than finding the meeting word for two outgoing lanes.

## Frozen final-test prediction results

{markdown_table(predictions.select("model", "mae", "precision", "recall", "brier_score"))}

## Bounded final-test searches

{markdown_table(summary)}

The table averages profile/cohort statistics equally. Query timing includes CPU feature assembly, inference and queue work, excluding graph/model loading, database access and HTTP. The BFS control uses the same Python heap engine as learned candidates. The separately timed unrestricted igraph reference is in test-routes/summary.csv and is not subject to the Python expansion budget. No prediction-error improvement should be described as a production speedup.

![Distance calibration and search success versus latency](comparison.png)

## Evidence

- ../selection.json: validation-only frozen candidates and selection rule.
- ../screening and ../confirmation: complete recipes, status, logs and checkpoints.
- test-predictions: saved predictions, errors by profile/cohort/distance, and paired target-bootstrap MAE differences.
- test-routes: query-level outcomes, exact lengths, expansion counts and latency.
- ../generalization: separate source-held-out and rule-held-out validation scores.
- ../data/embedding_audit.json: exact vector reuse examples and norm diagnostics.

The final-test target groups were not used for fitting or selection. Every partition uses the same known dictionary graph. Performance on a different dictionary graph has not been measured. Source/rule-held-out follow-ups have different partitions and must be compared within their own split.
"""
    (final / "REPORT.md").write_text(text)
    shutil.copy2(root / "data/ready.json", final / "dataset_audit.json")
    shutil.copy2(root / "data/embedding_audit.json", final / "embedding_audit.json")
