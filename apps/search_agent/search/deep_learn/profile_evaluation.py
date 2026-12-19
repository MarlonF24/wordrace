"""Assess fixed candidates through prediction errors, bounded routes and paired uncertainty.

Validation measurements support selection. Final-test measurements are requested
only after the round has frozen its candidate list. Word IDs, source cohorts and
held-out target groups remain attached to every saved prediction and query.
"""

from __future__ import annotations

import gc
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch

from search_agent.search.deep_learn.graph_features import GraphFeatureIndex
from search_agent.search.deep_learn.models import ExperimentModel, load_model
from search_agent.search.deep_learn.profile_data import ExampleMetadata, SourceCohort
from search_agent.search.deep_learn.profile_plans import RoundSettings
from search_agent.search.deep_learn.route_evaluation import (
    Heuristic,
    ModelHeuristic,
    benchmark_routes,
    summarize_routes,
)
from search_agent.search.deep_learn.training import DataSettings, sha256_file
from search_agent.search.deep_learn.tree_baseline import TreeBundle
from search_agent.search.network_analysis import load_network
from search_agent.search.profiles import game_profiles


def candidate_data(directory: Path) -> DataSettings:
    """Read which dataset, graph measurements and partitions a saved model used."""
    return DataSettings.model_validate(
        json.loads((directory / "config.json").read_text())["data"]
    )


def candidate_model(directory: Path) -> ExperimentModel | TreeBundle:
    """Load a local experiment artifact for CPU inference, never serving promotion."""
    if (directory / "trees.joblib").exists():
        return TreeBundle.load(directory / "trees.joblib")
    return load_model(directory / "candidate_model.pt", torch.device("cpu"))


@torch.inference_mode()
def prediction_diagnostics(
    directories: Sequence[Path], partition: int, output: Path
) -> pl.DataFrame:
    """Save all predictions and errors by profile, cohort and distance for one partition.

    Partition 1 is validation. Partition 2 is final test. Callers must freeze test
    candidates before requesting partition 2. Grouped target-bootstrap comparisons
    are written alongside the row-level evidence.
    """
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    for directory in directories:
        destination = output / f"{directory.name}.parquet"
        if destination.exists():
            frames.append(pl.read_parquet(destination))
            continue
        data = candidate_data(directory)
        payload = torch.load(data.path, weights_only=True, mmap=True)
        if data.examples_path is None:
            raise ValueError(
                "Representative evaluation requires explicit endpoint IDs."
            )
        metadata = torch.load(data.examples_path, weights_only=True)
        identity = json.loads((directory / "identity.json").read_text())
        if identity["examples_sha256"] != sha256_file(data.examples_path):
            raise ValueError("Candidate endpoint metadata differs from training.")
        if identity["dataset_sha256"] != metadata["dataset_sha256"] or metadata[
            "dataset_sha256"
        ] != sha256_file(data.path):
            raise ValueError("Candidate, endpoint metadata and dataset hashes differ.")
        extra = None
        if data.structural_path:
            if identity["structural_sha256"] != sha256_file(data.structural_path):
                raise ValueError("Candidate graph features differ from training.")
            extra = torch.load(data.structural_path, weights_only=True, mmap=True)[
                "features"
            ]
        indices = torch.load(directory / "split_indices.pt", weights_only=True)[
            partition
        ]
        model = candidate_model(directory)
        predictions, probabilities = [], []
        # Slice the shared dataset in batches instead of copying every language row.
        for batch in indices.split(1024):
            values = payload["features"][batch]
            if extra is not None:
                values = torch.cat((values, extra[batch]), dim=1)
            result = (
                model(values)
                if isinstance(model, ExperimentModel)
                else model.predict(values.numpy())
            )
            predictions.append(result.cost.numpy())
            probabilities.append(result.reachable_logit.sigmoid().numpy())
        ids = metadata["node_pairs"][indices].numpy()
        frame = pl.DataFrame(
            {
                "row": indices.numpy(),
                "source": ids[:, 0],
                "target": ids[:, 1],
                "profile": [
                    metadata["profiles"][int(i)]
                    for i in metadata["profile_ids"][indices]
                ],
                "cohort": metadata["kinds"][indices].numpy(),
                "label": payload["labels"][indices].numpy(),
                "prediction": np.concatenate(predictions),
                "probability": np.concatenate(probabilities),
            }
        ).with_columns(pl.lit(directory.name).alias("model"))
        frame.write_parquet(destination)
        frames.append(frame)
        del payload, extra, model
        gc.collect()
    rows = pl.concat(frames)
    # Report source cohorts separately: their class priors and difficulty differ by design.
    rows.filter(pl.col("label") >= 0).with_columns(
        (pl.col("prediction") - pl.col("label")).abs().alias("error")
    ).group_by("model", "profile", "cohort", "label").agg(
        pl.len().alias("count"),
        pl.col("error").mean().alias("mae"),
        pl.col("prediction").mean().alias("mean_prediction"),
    ).sort("model", "profile", "cohort", "label").write_csv(
        output / "distance_groups.csv"
    )
    summary = (
        rows.group_by("model")
        .agg(
            pl.len().alias("rows"),
            (pl.col("prediction") - pl.col("label"))
            .abs()
            .filter(pl.col("label") >= 0)
            .mean()
            .alias("mae"),
            ((pl.col("probability") >= 0.5) & (pl.col("label") >= 0))
            .sum()
            .alias("true_positive"),
            (pl.col("label") >= 0).sum().alias("reachable"),
            (pl.col("probability") >= 0.5).sum().alias("predicted_reachable"),
            ((pl.col("probability") - (pl.col("label") >= 0).cast(pl.Float32)) ** 2)
            .mean()
            .alias("brier_score"),
        )
        .with_columns(
            (pl.col("true_positive") / pl.col("reachable").clip(1)).alias("recall"),
            (pl.col("true_positive") / pl.col("predicted_reachable").clip(1)).alias(
                "precision"
            ),
        )
        .sort("mae")
    )
    summary.write_csv(output / "summary.csv")
    return summary


def zero_heuristic(sources: np.ndarray, target: int) -> np.ndarray:
    """Give every remaining path zero estimated cost for the common BFS control."""
    return np.zeros(len(sources), dtype=np.float32)


def choose_cases(
    indices: torch.Tensor,
    metadata: ExampleMetadata,
    labels: torch.Tensor,
    profile_id: int,
    per_cohort: int,
) -> list[tuple[int, int, float, int]]:
    """Choose fixed profile-specific cases, preferring different targets within each cohort.

    Cohorts 0, 1 and 2 are evaluated separately. The seed is fixed across all model
    comparisons. Sampling only uses the requested validation or final-test indices.
    """
    rng = np.random.default_rng(2027)
    selected = []
    for cohort in (
        SourceCohort.UNIFORM,
        SourceCohort.DISTANCE_STRATIFIED,
        SourceCohort.NEXT_WORD_CHOICES,
    ):
        pool = indices[
            (metadata["profile_ids"][indices] == profile_id)
            & (metadata["kinds"][indices] == cohort)
        ].numpy()
        used_targets = set()
        for row in rng.permutation(pool):
            source, target = metadata["node_pairs"][row].tolist()
            if target in used_targets or source == target:
                continue
            used_targets.add(target)
            selected.append((source, target, float(labels[row]), cohort.value))
            if len(used_targets) == per_cohort:
                break
        if len(used_targets) < per_cohort:
            raise ValueError(
                "Too few independent target cases for this benchmark budget."
            )
    return selected


def route_diagnostics(
    settings: RoundSettings,
    directories: Sequence[Path],
    partition: int,
    output: Path,
    per_cohort: int,
) -> pl.DataFrame:
    """Benchmark all candidates with identical cases, warmed CPU scoring and graph rules."""
    output.mkdir(parents=True, exist_ok=True)
    data = candidate_data(directories[0])
    if data.examples_path is None:
        raise ValueError("Route cases require explicit endpoint metadata.")
    metadata = torch.load(data.examples_path, weights_only=True)
    labels = torch.load(data.path, weights_only=True, mmap=True)["labels"]
    indices = torch.load(directories[0] / "split_indices.pt", weights_only=True)[
        partition
    ]
    for directory in directories[1:]:
        other = torch.load(directory / "split_indices.pt", weights_only=True)[partition]
        if not torch.equal(indices, other):
            raise ValueError(
                "Route candidates must share the exact evaluation partition."
            )
    embeddings = np.load(
        settings.root / "resources/vertex_embeddings.npy", mmap_mode="r"
    )
    frames = []
    for profile_id, (name, constraints) in enumerate(game_profiles().items()):
        complete = output / f"{name}.complete"
        path = output / f"{name}.parquet"
        if complete.exists():
            frames.append(pl.read_parquet(path))
            continue
        print(f"Route evaluation: {output.name}/{name}", flush=True)
        graph = load_network(constraints, settings.root / "resources/graph")
        spread = GraphFeatureIndex.load(settings.root / "data" / name / "index.npz")
        random = GraphFeatureIndex.load(
            settings.root / "data" / name / "random_index.npz"
        )
        heuristics: dict[str, Heuristic] = {
            "python-bfs": zero_heuristic,
            "alt": spread.lower_bound,
            "alt-certified": spread.lower_bound,
        }
        for directory in directories:
            candidate = candidate_data(directory)
            index = (
                random
                if candidate.structural_path
                and candidate.structural_path.name == "structure_random.pt"
                else spread
            )
            model = candidate_model(directory)
            heuristics[directory.name] = ModelHeuristic(
                model, index, embeddings, constraints
            )
            heuristics[directory.name + "+reach"] = ModelHeuristic(
                model,
                index,
                embeddings,
                constraints,
                reachability_penalty=settings.reachability_penalty,
            )
        cases = choose_cases(indices, metadata, labels, profile_id, per_cohort)
        frame = benchmark_routes(
            graph,
            cases,
            heuristics,
            settings.route_budgets,
            settings.query_seconds,
            name,
            path,
            spread,
        )
        frames.append(frame)
        complete.write_text("complete\n")
        del graph, spread, random, heuristics
        gc.collect()
    combined = pl.concat(frames, how="vertical_relaxed")
    summarize_routes(combined).write_csv(output / "summary.csv")
    return combined


def rank_routes(rows: pl.DataFrame, names: Sequence[str], budget: int) -> list[str]:
    """Rank equal-weight profile/cohort success, then path excess and slow-case latency.

    Each profile/cohort has equal influence, preventing an easy large component
    from overwhelming the default game. The igraph reference is excluded because
    it runs unrestricted. This ranking uses validation queries only.
    """
    selected = rows.filter(
        pl.col("algorithm").is_in(names) & (pl.col("budget") == budget)
    )
    summary = (
        summarize_routes(selected)
        .group_by("algorithm")
        .agg(
            pl.col("success_rate").mean().alias("success"),
            pl.col("mean_extra_moves").mean().fill_null(1e9).alias("excess"),
            pl.col("p95_ms").mean().alias("latency"),
        )
        .sort(
            ["success", "excess", "latency", "algorithm"],
            descending=[True, False, False, False],
        )
    )
    return summary["algorithm"].to_list()


def bootstrap_distance_comparison(output: Path, reference: str) -> None:
    """Compare reachable MAE with the control, resampling whole held-out target words."""
    baseline = (
        pl.read_parquet(output / f"{reference}.parquet")
        .select(
            "row",
            "target",
            "label",
            (pl.col("prediction") - pl.col("label")).abs().alias("baseline_error"),
        )
        .filter(pl.col("label") >= 0)
    )
    reports = []
    for path in sorted(output.glob("*.parquet")):
        candidate = pl.read_parquet(path).select(
            "row",
            (pl.col("prediction") - pl.col("label")).abs().alias("candidate_error"),
        )
        paired = baseline.join(candidate, on="row", validate="1:1")
        groups = paired.group_by("target").agg(
            pl.len().alias("count"),
            (pl.col("candidate_error") - pl.col("baseline_error"))
            .sum()
            .alias("difference"),
        )
        counts, differences = (
            groups["count"].to_numpy(),
            groups["difference"].to_numpy(),
        )
        draws = np.random.default_rng(2027).integers(
            len(groups), size=(2000, len(groups))
        )
        deltas = differences[draws].sum(axis=1) / counts[draws].sum(axis=1)
        reports.append(
            {
                "model": path.stem,
                "reference": reference,
                "mae_difference": float(differences.sum() / counts.sum()),
                "target_bootstrap_95_percent": np.quantile(
                    deltas, [0.025, 0.975]
                ).tolist(),
                "target_groups": len(groups),
            }
        )
    (output / "paired_target_bootstrap.json").write_text(json.dumps(reports, indent=2))


def bootstrap_search_comparison(rows: pl.DataFrame, output: Path, budget: int) -> None:
    """Estimate paired search-success differences by resampling complete target words.

    Intervals pool reachable query rows across profiles and cohorts. The selection
    score instead gives equal weight to each profile/cohort. Both aggregations are
    identified explicitly so their values are interpreted in the correct context.
    """
    # Match each candidate to BFS on the exact same reachable queries and budget.
    reachable = rows.filter((pl.col("budget") == budget) & (pl.col("exact") >= 0))
    keys = ["profile", "case", "cohort", "target"]
    baseline = reachable.filter(pl.col("algorithm") == "python-bfs").select(
        *keys, (pl.col("status") == "success").cast(pl.Int32).alias("baseline_success")
    )
    reports = []
    for name in sorted(reachable["algorithm"].unique()):
        candidate = reachable.filter(pl.col("algorithm") == name).select(
            *keys,
            (pl.col("status") == "success").cast(pl.Int32).alias("candidate_success"),
        )
        groups = (
            baseline.join(candidate, on=keys, validate="1:1")
            .group_by("target")
            .agg(
                pl.len().alias("count"),
                (pl.col("candidate_success") - pl.col("baseline_success"))
                .sum()
                .alias("difference"),
            )
        )
        counts, differences = (
            groups["count"].to_numpy(),
            groups["difference"].to_numpy(),
        )
        draws = np.random.default_rng(2027).integers(
            len(groups), size=(2000, len(groups))
        )
        samples = differences[draws].sum(axis=1) / counts[draws].sum(axis=1)
        reports.append(
            {
                "algorithm": name,
                "reference": "python-bfs",
                "budget": budget,
                "reachable_query_success_difference": float(
                    differences.sum() / counts.sum()
                ),
                "target_bootstrap_95_percent": np.quantile(
                    samples, [0.025, 0.975]
                ).tolist(),
                "target_groups": len(groups),
            }
        )
    output.write_text(json.dumps(reports, indent=2))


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
        title="Distance calibration; bin counts are in the CSV files",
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
