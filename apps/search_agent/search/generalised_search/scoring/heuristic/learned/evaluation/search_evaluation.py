"""Compare models on the same word pairs and game rules.

Use prediction_report to check estimated route costs and reachability.
Use route_report to run actual searches and see how often each model
helps find a route within the budget. A model can predict costs accurately
and still explore the wrong words first. For the timing of one search,
see search_execution.search_case.
"""

from __future__ import annotations

import asyncio
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from search_agent.db import GameMode
from search_agent.search.benchmark import BenchmarkReference
from search_agent.search.contracts import SearchPolicies, SearchPolicy
from search_agent.search.graph.artifacts import GRAPH_NODES_FILENAME
from search_agent.search.network_analysis.analysis import load_network
from torch import Tensor

from ..artifacts import (
    sha256_file,
)
from ..data.route_examples import (
    RuleCase,
)
from ..features.graph.lookup import (
    EmptyGraphFeatures,
    GraphFeatureLookup,
    GraphFeatureSettings,
)
from ..models.bundles import (
    load_inference,
)
from .report_tables import read_route_queries
from .search_execution import (
    VertexHeuristic,
    search_case,
)


@lru_cache(maxsize=8)
def dataset_digest(path: Path) -> str:
    """Hash each immutable evaluation dataset once across candidate comparisons."""
    return sha256_file(path)


class EvaluationCandidate(BaseModel):
    """Record how to reconstruct a completed candidate's numerical inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str | None = None
    """Report label; None uses the training directory's name. Labels must be unique."""
    is_admissible: bool = False
    """Caller assertion about the final heuristic estimates used by this evaluation."""
    is_consistent: bool = False
    """Caller assertion of consistency for those final estimates and query rules."""
    directory: Path
    """Completed training directory with candidate_model.pt and identity.json."""
    features: GraphFeatureSettings | None
    """Shared input specification. None represents a rule-only model."""
    language: bool = False
    """Whether fixed language vectors are included during training and scoring."""
    weights: Path = Path("candidate_model.pt")
    """Model artifact path, resolved relative to directory when not absolute."""
    control: bool = False
    """Whether this candidate is designated as the control for comparisons."""
    search: SearchPolicies = Field(default_factory=SearchPolicies)
    """Ordering and execution choices for regular and Collide evaluation."""
    missing_language_vectors: Literal["zero", "unavailable"] = "zero"
    """Whether absent vectors are replaced by zeros or their words receive unavailable scores."""


def load_candidate(directory: Path) -> EvaluationCandidate:
    """Read a completed trial's checked feature description, independently of its name."""
    return EvaluationCandidate.model_validate_json(
        (directory / "inference.json").read_text()
    )


def predict_rows(
    candidate: EvaluationCandidate, dataset: Path, indices: Tensor, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Predict selected rows without copying the complete dataset into memory."""
    # Map base rows and verify any graph file belongs to this exact dataset.
    base = torch.load(dataset / "dataset.pt", mmap=True, weights_only=True)
    extra = None
    if candidate.features:
        spec = candidate.features
        extra = torch.load(
            dataset / spec.dataset_filename,
            mmap=True,
            weights_only=True,
        )
        if extra["dataset_sha256"] != dataset_digest(dataset / "dataset.pt"):
            raise ValueError("Feature sidecar differs from its dataset.")
    # Check column meanings when reconstructing the trained network.
    columns = tuple(extra["schema"]) if extra else ()
    model = load_inference(
        candidate.directory / candidate.weights,
        device,
        expected_graph_columns=columns,
    )
    # Predict bounded batches while preserving the selected row order.
    costs, probabilities = [], []
    with torch.inference_mode():
        for rows in indices.split(1024):
            values = base["features"][rows]
            if extra is not None:
                values = torch.cat((values, extra["features"][rows]), dim=1)
            result = model(values.to(device))
            costs.append(result.cost.cpu())
            probabilities.append(result.reachable_logit.sigmoid().cpu())
    return torch.cat(costs).numpy(), torch.cat(probabilities).numpy()


def prediction_report(
    candidates: list[EvaluationCandidate],
    root: Path,
    partition: int,
    output: Path,
    fresh: Path | None = None,
) -> pl.DataFrame:
    """Report reachable-cost spread and classification for known and unseen rules.

    Validation uses partition 1. Final evaluation uses partition 2 after freezing
    candidate selection. Fresh targets are generated only for final assessment.
    """
    output.mkdir(parents=True, exist_ok=True)
    # Recover held-out targets from the same partition used by every fit.
    training = root / "data/training"
    metadata = torch.load(training / "examples.pt", weights_only=True)
    splits = torch.load(candidates[0].directory / "split_indices.pt", weights_only=True)
    goals = metadata["node_pairs"][splits[partition], 1].unique()
    stages = [("known_rules", training, splits[partition])]
    unknown = root / "data" / ("validation" if partition == 1 else "test")
    unknown_meta = torch.load(unknown / "examples.pt", weights_only=True)
    stages.append(
        (
            "unseen_rules",
            unknown,
            torch.isin(unknown_meta["node_pairs"][:, 1], goals).nonzero().flatten(),
        )
    )
    # Fresh targets are generated after selection and never enter model fitting.
    if fresh:
        fresh_meta = torch.load(fresh / "test/examples.pt", weights_only=True)
        stages.append(
            (
                "fresh_targets",
                fresh / "test",
                torch.arange(len(fresh_meta["node_pairs"])),
            )
        )
    # Compare identical target partitions, including across independent fitting seeds.
    for candidate in candidates[1:]:
        other = torch.load(candidate.directory / "split_indices.pt", weights_only=True)
        if any(
            not torch.equal(left, right)
            for left, right in zip(splits[1:], other[1:], strict=True)
        ):
            raise ValueError("Candidate target partitions differ.")
    summaries, groups = [], []

    # Evaluate each saved dataset partition against its corresponding reachability labels.
    for scope, dataset, indices in stages:
        labels = torch.load(dataset / "dataset.pt", mmap=True, weights_only=True)[
            "labels"
        ][indices].numpy()

        # Measure each selected model on the same frozen examples.
        for candidate in candidates:
            name = candidate.directory.name
            costs, probabilities = predict_rows(
                candidate, dataset, indices, torch.device("cpu")
            )
            reachable = labels >= 0
            errors = costs[reachable] - labels[reachable]
            positive = probabilities >= 0.5
            correct_positive = int((positive & reachable).sum())
            summaries.append(
                {
                    "model": name,
                    "scope": scope,
                    "rows": len(labels),
                    "reachable": int(reachable.sum()),
                    "mae": float(np.abs(errors).mean()) if len(errors) else None,
                    "residual_std": float(errors.std()) if len(errors) else None,
                    "precision": correct_positive / max(1, int(positive.sum())),
                    "recall": correct_positive / max(1, int(reachable.sum())),
                }
            )
            for label_cost in np.unique(labels[reachable]):
                selected = costs[labels == label_cost]
                groups.append(
                    {
                        "model": name,
                        "scope": scope,
                        "cost": float(label_cost),
                        "count": len(selected),
                        "mean": float(selected.mean()),
                        "p10": float(np.quantile(selected, 0.1)),
                        "p90": float(np.quantile(selected, 0.9)),
                        "mae": float(np.abs(selected - label_cost).mean()),
                    }
                )
            pl.DataFrame(
                {
                    "row": indices.numpy(),
                    "label": labels,
                    "cost": costs,
                    "reachable_probability": probabilities,
                }
            ).write_parquet(output / f"{name}-{scope}.parquet")
    # Save both aggregate errors and spread at each exact cost.
    frame = pl.DataFrame(summaries)
    frame.write_csv(output / "summary.csv")
    spread = pl.DataFrame(groups)
    spread.write_csv(output / "cost-spread.csv")
    plot_prediction_spread(spread, output / "prediction-spread.png")
    return frame


def plot_prediction_spread(frame: pl.DataFrame, path: Path) -> None:
    """Show uncertainty per true cost, with counts available in the paired CSV."""
    import matplotlib.pyplot as plt

    scopes = frame["scope"].unique(maintain_order=True).to_list()
    figure, axes = plt.subplots(
        1, len(scopes), figsize=(6 * len(scopes), 5), squeeze=False
    )

    # Draw one panel per dataset scope so held-out behavior remains visible.
    for axis, scope in zip(axes[0], scopes, strict=True):
        selected = frame.filter(pl.col("scope") == scope)
        maximum = float(selected["cost"].to_numpy().max())
        axis.plot(
            [0, maximum], [0, maximum], color="black", linestyle="--", linewidth=1
        )
        for model in selected["model"].unique(maintain_order=True):
            rows = selected.filter(pl.col("model") == model).sort("cost")
            axis.plot(rows["cost"], rows["mean"], label=model)
            axis.fill_between(
                rows["cost"].to_numpy(),
                rows["p10"].to_numpy(),
                rows["p90"].to_numpy(),
                alpha=0.1,
            )
        axis.set(xlabel="Exact directed moves", ylabel="Predicted moves", title=scope)
        axis.legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def route_report(
    candidates: list[EvaluationCandidate],
    root: Path,
    graph_dir: Path,
    embeddings_path: Path,
    partition: int,
    output: Path,
    budget: int,
    modes: tuple[GameMode, ...] = (GameMode.REGULAR,),
    fresh: Path | None = None,
    case_limit: int | None = None,
    include_oracle: bool = False,
    query_counts: tuple[int, int, int] = (8, 8, 4),
    case_shard: tuple[int, int] | None = None,
) -> pl.DataFrame:
    """Compare fixed cases through the production engine with each candidate's policies.

    Rule cases and held-out targets are frozen independently of the models. The
    same queries apply to every candidate. query_counts specifies random reachable,
    cost-stratified reachable and random unreachable samples per rule case.
    Exact reference computations and model/table loading are excluded from timing.
    """

    names = [candidate.name or candidate.directory.name for candidate in candidates]
    if len(names) != len(set(names)) or set(names) & {
        "breadth-first",
        "exact-cost-oracle",
    }:
        raise ValueError(
            "Candidate report names must be distinct and cannot name built-in controls."
        )

    # Restrict the directed-distance diagnostic to its regular-search objective.
    if include_oracle and modes != (GameMode.REGULAR,):
        raise ValueError("The directed-cost oracle is a regular-search diagnostic.")
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(
        ((fresh if fresh else root / "data") / "inputs.json").read_text()
    )
    cases = [RuleCase.model_validate(case) for case in config["cases"]]
    metadata = torch.load(root / "data/training/examples.pt", weights_only=True)
    splits = torch.load(candidates[0].directory / "split_indices.pt", weights_only=True)
    goals = metadata["node_pairs"][splits[partition], 1].unique()

    # Include familiar rules and wholly unseen masks, with an explicit optional screening cap.
    selected_cases = (
        cases
        if fresh
        else [
            case
            for case in cases
            if case.stage == ("validation" if partition == 1 else "test")
            or (case.stage == "training" and case.cohort == "standard")
        ]
    )

    # Retain both familiar and held-out rule cases when limiting the evaluation population.
    if case_limit:
        known = [case for case in selected_cases if case.stage == "training"]
        unknown = [case for case in selected_cases if case.stage != "training"]
        selected_cases = (
            known[: case_limit // 2] + unknown[: case_limit - case_limit // 2]
        )

    # Assign complete cases to workers so query identities remain stable across shards.
    if case_shard is not None:
        worker, workers = case_shard
        selected_cases = [
            case
            for index, case in enumerate(selected_cases)
            if index % workers == worker
        ]
    nodes = pl.read_parquet(graph_dir / GRAPH_NODES_FILENAME).sort("node_id")
    words = nodes["word"].to_list()
    word_ids = {word: index for index, word in enumerate(words)}
    embeddings = np.load(embeddings_path, mmap_mode="r")

    # Share immutable model/table objects. Query-local feature caches are created separately.
    specifications = {
        candidate.features for candidate in candidates if candidate.features is not None
    }
    providers: dict[GraphFeatureSettings, GraphFeatureLookup] = {}

    # Load shared graph measurements once at the widest prefix required by any candidate.
    if specifications:
        combined = GraphFeatureSettings(
            landmarks=max(spec.landmarks for spec in specifications),
            filtered_local=any(spec.filtered_local for spec in specifications),
            relation_histograms=any(
                spec.relation_histograms for spec in specifications
            ),
            witness_references=max(spec.witness_references for spec in specifications),
            target_neighbourhood=any(
                spec.target_neighbourhood for spec in specifications
            ),
        )
        shared = GraphFeatureLookup.load(root / "data/tables", combined)

        # Prepare each distinct feature schema over the shared immutable graph measurements.
        for spec in specifications:
            provider = GraphFeatureLookup(
                shared.raw, shared.lemma, shared.incoming, shared.outgoing, spec
            )
            provider.relations = shared.relations if spec.relation_histograms else None
            provider.paths = shared.paths if spec.witness_references else None
            providers[spec] = provider
    prepared = [
        (
            candidate,
            load_inference(
                candidate.directory / candidate.weights,
                torch.device("cpu"),
                expected_graph_columns=providers[candidate.features].schema()
                if candidate.features
                else (),
            ),
        )
        for candidate in candidates
    ]
    frames = []

    # Reuse or prepare the frozen query population independently for each rule case.
    for case in selected_cases:
        case_directory = output.parent / "cases" if case_shard else output
        case_directory.mkdir(parents=True, exist_ok=True)
        path = case_directory / f"case-{case.identifier}.parquet"

        # A partial run can resume only if the existing results cover the same modes.
        if path.exists():
            previous = read_route_queries(path)
            if set(previous["mode"]) != set(modes):
                raise ValueError(
                    f"{path} covers different game modes. Choose a new output directory."
                )
            frames.append(previous)
            continue

        directory = fresh / "test" if fresh else root / "data" / case.stage
        rows = torch.load(directory / "examples.pt", weights_only=True)
        labels = torch.load(directory / "dataset.pt", mmap=True, weights_only=True)[
            "labels"
        ]
        selected = rows["profile_ids"] == case.identifier

        # Restrict archived examples to the selected targets when fresh targets are not requested.
        if not fresh:
            selected &= torch.isin(rows["node_pairs"][:, 1], goals)
        selected = selected.nonzero().flatten()

        # Sample distinct pairs across target words, keeping natural and hard populations identifiable.
        queries, used = [], set()
        rng = np.random.default_rng(6251 + case.identifier)
        for cohort, reachable, count in (
            (0, True, query_counts[0]),
            (1, True, query_counts[1]),
            (0, False, query_counts[2]),
        ):
            eligible = selected[
                (rows["kinds"][selected] == cohort)
                & ((labels[selected] >= 0) == reachable)
            ]
            accepted = 0
            for row in rng.permutation(eligible.numpy()).tolist():
                pair = tuple(rows["node_pairs"][row].tolist())
                if pair in used:
                    continue
                queries.append((pair, int(row)))
                used.add(pair)
                accepted += 1
                if accepted == count:
                    break
        graph = load_network(
            case.constraints, graph_dir, direction=case.constraints.edge_direction
        )

        # Only Collide needs two forward BFS arrays per query. Regular labels already exist.
        oracles, costs_to_target = {}, {}
        for (source, target), row in queries:
            values = {GameMode.REGULAR: float(labels[row])}

            # Compute the exact common-descendant cost for the Collide reference.
            if GameMode.COLLIDE in modes:
                path_costs = np.asarray(
                    graph.distances(source=[source, target], mode="out"),
                    dtype=np.float32,
                )
                meeting = float((path_costs[0] + path_costs[1]).min())
                values[GameMode.COLLIDE] = meeting if np.isfinite(meeting) else -1

            # Cache reverse distances for repeated regular-search targets.
            if include_oracle and target not in costs_to_target:
                costs_to_target[target] = np.asarray(
                    graph.distances(source=[target], mode="in")[0], dtype=np.float32
                )
            oracles[(source, target)] = values

        # Controls are algorithms, not replacement trained models.
        records = []
        experiments = [
            ("breadth-first", None, None),
            *[
                (candidate.name or candidate.directory.name, candidate, model)
                for candidate, model in prepared
            ],
        ]

        # Include the exact-cost diagnostic alongside the selected learned candidates.
        if include_oracle:
            experiments.append(("exact-cost-oracle", None, None))

        # Evaluate each candidate and control on the same objectives and frozen queries.
        for name, candidate, model in experiments:
            for mode in modes:
                policy = (
                    candidate.search.for_mode(mode)
                    if candidate is not None
                    else SearchPolicy(ordering="uniform_cost")
                )
                if name == "exact-cost-oracle":
                    policy = SearchPolicy()
                for (source, target), row in queries:
                    if candidate is not None and model is not None:
                        scorer = VertexHeuristic(
                            model,
                            providers[candidate.features]
                            if candidate.features
                            else EmptyGraphFeatures(),
                            embeddings,
                            case.constraints,
                            policy.unreachable_penalty,
                            candidate.missing_language_vectors == "unavailable",
                        )
                    elif name == "exact-cost-oracle":
                        scorer = lambda sources, goal, target_costs=costs_to_target: (
                            np.nan_to_num(target_costs[goal][sources], posinf=1e6)
                        )
                    else:
                        scorer = lambda sources, goal: np.zeros(
                            len(sources), dtype=np.float32
                        )
                    exact = oracles[(source, target)][mode]
                    reference = (
                        BenchmarkReference(status="reachable", cost=exact)
                        if exact >= 0
                        else BenchmarkReference(status="unreachable")
                    )
                    result = asyncio.run(
                        search_case(
                            graph,
                            words,
                            word_ids,
                            source,
                            target,
                            scorer,
                            budget,
                            mode,
                            2.0,
                            policy,
                            lookup_constraints=case.constraints,
                            is_admissible=candidate.is_admissible
                            if candidate
                            else False,
                            is_consistent=candidate.is_consistent
                            if candidate
                            else False,
                            reference=reference,
                        )
                    )

                    # Add dataset identity; timing, validation, and excess cost come from the shared benchmark.
                    result.update(
                        model=name,
                        case=case.identifier,
                        scope="fresh_targets"
                        if fresh
                        else (
                            "known_rules"
                            if case.stage == "training"
                            else "unseen_rules"
                        ),
                        mode=mode.value,
                        source=source,
                        target=target,
                        exact=exact,
                        reachable=exact >= 0,
                        cohort=int(rows["kinds"][row]),
                    )
                    records.append(result)
        frame = pl.DataFrame(records)
        frame.write_parquet(path)
        frames.append(frame)
        print(f"Route case {case.identifier} complete at budget {budget}.", flush=True)
    results = pl.concat(frames, how="diagonal_relaxed")
    return write_route_report(results, output)


def write_route_report(results: pl.DataFrame, output: Path) -> pl.DataFrame:
    """Save individual searches and summarize how well each model found routes.

    queries.parquet keeps every query. The CSVs compare pairs known to be
    connected, including failed attempts. by-case.csv describes each set
    of rules. summary.csv averages those results with equal weight per case.

    For example, if the 95th percentile times are 20 ms and 80 ms, p95_ms
    in the summary is 50 ms even if one case has ten times as many queries.
    """
    # Keep unreachable examples for diagnosis even though they cannot be solved.
    results.write_parquet(output / "queries.parquet")

    # Failures still take time. Only successful routes have a number of extra moves.
    grouped = (
        results.filter(pl.col("reachable"))
        .group_by("model", "scope", "mode", "case")
        .agg(
            pl.col("success").mean().alias("success_rate"),
            pl.col("extra_moves").mean(),
            pl.col("scored_words").mean(),
            (pl.col("first_solution_seconds").median() * 1000).alias("median_first_ms"),
            (pl.col("seconds").quantile(0.95) * 1000).alias("p95_ms"),
            pl.len().alias("reachable_queries"),
        )
    )
    grouped.write_csv(output / "by-case.csv")

    # Give each rule case equal influence, even when few pairs are reachable.
    summary = (
        grouped.group_by("model", "scope", "mode")
        .agg(
            pl.col("success_rate").mean(),
            pl.col("p95_ms").mean(),
            pl.col("extra_moves").mean(),
            pl.col("scored_words").mean(),
            pl.col("median_first_ms").mean(),
            pl.col("reachable_queries").sum(),
        )
        .sort("success_rate", descending=True)
    )
    summary.write_csv(output / "summary.csv")
    plot_searches(grouped, output / "search-comparison.png")
    return summary


def plot_searches(cases: pl.DataFrame, path: Path) -> None:
    """Plot success rates across rules against the mean of their 95th percentile times.

    Error bars span the 10th to 90th percentiles across rule cases. They describe
    variation between settings, rather than confidence in a population mean.
    """
    import matplotlib.pyplot as plt

    groups = cases.select("scope", "mode").unique(maintain_order=True).rows()
    figure, axes = plt.subplots(
        max(1, len(groups)), 2, figsize=(13, 4 * max(1, len(groups))), squeeze=False
    )
    # Sparse-rule shards can contain no reachable pairs. Keep that outcome explicit.
    if not groups:
        axes[0, 0].text(
            0.5, 0.5, "No reachable query pairs in this assessment", ha="center"
        )
        axes[0, 0].set_axis_off()
        axes[0, 1].set_axis_off()

    # Plot each rule scope and game objective separately.
    for row, (scope, mode) in enumerate(groups):
        selected = cases.filter((pl.col("scope") == scope) & (pl.col("mode") == mode))
        for model in selected["model"].unique(maintain_order=True):
            values = selected.filter(pl.col("model") == model)
            success = values["success_rate"].to_numpy()
            low, high = np.quantile(success, [0.1, 0.9])
            mean = float(success.mean())
            axes[row, 0].plot([low, high], [model, model], alpha=0.5)
            axes[row, 0].scatter([mean], [model], s=25)
            axes[row, 1].scatter([values["p95_ms"].mean()], [mean], label=model, s=25)
        axes[row, 0].set(
            xlabel="Solved fraction: mean and 10–90% across settings",
            title=f"{scope}, {mode}",
            xlim=(-0.02, 1.02),
        )
        axes[row, 1].set(
            xlabel="Mean of each setting's p95 latency (ms)",
            ylabel="Mean solved fraction",
            ylim=(-0.02, 1.02),
        )
        axes[row, 1].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
