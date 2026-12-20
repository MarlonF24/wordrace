"""Evaluate general models on new targets, unseen masks and actual two-lane searches."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Collection
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession
from torch import Tensor

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.data.route_examples import RuleCase
from search_agent.search.deep_learn.features.encoding import PairInputEncoder
from search_agent.search.deep_learn.features.lookup import (
    GraphFeatureLookup,
    GraphFeatureSettings,
)
from search_agent.search.deep_learn.models.bundles import load_model
from search_agent.search.deep_learn.serving.predictor import PREDICTION_BATCH_SIZE
from search_agent.search.network_analysis import load_network
from search_agent.search.scoring import (
    AStarScorer,
    Heuristic,
    NodeScores,
    SearchNode,
    TargetBoundScorer,
)
from search_agent.search.search import (
    GeneralizedShortestPathSearch,
    NodePair,
    SearchEdge,
)


@lru_cache(maxsize=8)
def dataset_digest(path: Path) -> str:
    """Hash each immutable evaluation dataset once across candidate comparisons."""
    return sha256_file(path)


class Candidate(BaseModel):
    """Record how to reconstruct a completed candidate's numerical inputs.

    Attributes:
        directory: Completed training directory with candidate_model.pt and identity.json.
        features: Shared input specification. None represents a rule-only model.
        language: Whether fixed language vectors are included during training and scoring.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    directory: Path
    features: GraphFeatureSettings | None
    language: bool = False


def load_candidate(directory: Path) -> Candidate:
    """Read a completed trial's checked feature description, independently of its name."""
    return Candidate.model_validate_json((directory / "inference.json").read_text())


def predict_rows(
    candidate: Candidate, dataset: Path, indices: Tensor, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Predict selected rows without copying the complete dataset into memory."""
    # Map base rows and verify any graph file belongs to this exact dataset.
    base = torch.load(dataset / "dataset.pt", mmap=True, weights_only=True)
    extra = None
    if candidate.features:
        spec = candidate.features
        extra = torch.load(
            dataset / f"features-{spec.landmarks}-{int(spec.filtered_local)}.pt",
            mmap=True,
            weights_only=True,
        )
        if extra["dataset_sha256"] != dataset_digest(dataset / "dataset.pt"):
            raise ValueError("Feature sidecar differs from its dataset.")
    # Check column meanings when reconstructing the trained network.
    columns = tuple(extra["schema"]) if extra else ()
    model = load_model(
        candidate.directory / "candidate_model.pt",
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
    candidates: list[Candidate],
    root: Path,
    partition: int,
    output: Path,
    fresh: Path | None = None,
) -> pl.DataFrame:
    """Report reachable-distance spread and classification for known and unseen rules.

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
        if any(not torch.equal(left, right) for left, right in zip(splits, other)):
            raise ValueError("Candidate target partitions differ.")
    summaries, groups = [], []
    for scope, dataset, indices in stages:
        labels = torch.load(dataset / "dataset.pt", mmap=True, weights_only=True)[
            "labels"
        ][indices].numpy()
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
            for distance in np.unique(labels[reachable]):
                selected = costs[labels == distance]
                groups.append(
                    {
                        "model": name,
                        "scope": scope,
                        "distance": float(distance),
                        "count": len(selected),
                        "mean": float(selected.mean()),
                        "p10": float(np.quantile(selected, 0.1)),
                        "p90": float(np.quantile(selected, 0.9)),
                        "mae": float(np.abs(selected - distance).mean()),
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
    # Save both aggregate errors and spread at each exact distance.
    frame = pl.DataFrame(summaries)
    frame.write_csv(output / "summary.csv")
    spread = pl.DataFrame(groups)
    spread.write_csv(output / "distance-spread.csv")
    plot_prediction_spread(spread, output / "prediction-spread.png")
    return frame


def plot_prediction_spread(frame: pl.DataFrame, path: Path) -> None:
    """Show uncertainty per true distance, with counts available in the paired CSV."""
    import matplotlib.pyplot as plt

    scopes = frame["scope"].unique(maintain_order=True).to_list()
    figure, axes = plt.subplots(
        1, len(scopes), figsize=(6 * len(scopes), 5), squeeze=False
    )
    for axis, scope in zip(axes[0], scopes):
        selected = frame.filter(pl.col("scope") == scope)
        maximum = float(selected["distance"].to_numpy().max())
        axis.plot(
            [0, maximum], [0, maximum], color="black", linestyle="--", linewidth=1
        )
        for model in selected["model"].unique(maintain_order=True):
            rows = selected.filter(pl.col("model") == model).sort("distance")
            axis.plot(rows["distance"], rows["mean"], label=model)
            axis.fill_between(
                rows["distance"].to_numpy(),
                rows["p10"].to_numpy(),
                rows["p90"].to_numpy(),
                alpha=0.1,
            )
        axis.set(xlabel="Exact directed moves", ylabel="Predicted moves", title=scope)
        axis.legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


class IdHeuristic:
    """Score exported vertex IDs with identical numerical encoding to word serving."""

    def __init__(
        self,
        candidate: Candidate,
        tables: Path,
        embeddings: np.ndarray,
        rules: EdgeConstraints,
    ) -> None:
        """Load one CPU candidate and prepare shared inputs for the selected rules."""
        self.features = (
            GraphFeatureLookup.load(tables, candidate.features)
            if candidate.features
            else None
        )
        self.model = load_model(
            candidate.directory / "candidate_model.pt",
            torch.device("cpu"),
            expected_graph_columns=self.features.schema() if self.features else (),
        )
        self.embeddings, self.rules, self.language = (
            embeddings,
            rules,
            candidate.language,
        )
        self.encoder = PairInputEncoder(candidate.language)
        self.flags = torch.tensor(
            [
                [
                    float(rules.lemmatized),
                    *(
                        float(field in rules.available_lexical_fields)
                        for field in SelectableLexicalKey
                    ),
                    *(float(pos in rules.available_pos) for pos in WinkPosTag),
                ]
            ]
        )

    def __call__(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Limit each numerical prediction batch to the same size used in serving."""
        values = np.empty(len(sources), dtype=np.float32)
        for start in range(0, len(sources), PREDICTION_BATCH_SIZE):
            section = slice(start, start + PREDICTION_BATCH_SIZE)
            values[section] = self._batch(sources[section], target)
        return values

    @torch.inference_mode()
    def _batch(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Estimate remaining costs without pruning a legal move on model confidence."""
        if not len(sources):
            return np.empty(0, dtype=np.float32)
        source = torch.empty((len(sources), 0))
        target_tensor = source
        if self.language:
            source = torch.from_numpy(
                np.nan_to_num(self.embeddings[sources], nan=0, posinf=0, neginf=0)
            )
            target_tensor = torch.from_numpy(
                np.nan_to_num(self.embeddings[target], nan=0, posinf=0, neginf=0)
            ).expand_as(source)
        graph = torch.empty((len(sources), 0))
        if self.features:
            pairs = np.column_stack((sources, np.full(len(sources), target)))
            graph = torch.from_numpy(self.features.pairs(pairs, self.rules))
        result = self.model(
            self.encoder(
                source, target_tensor, self.flags.expand(len(sources), -1), graph
            )
        )
        values = result.cost.numpy().clip(0)
        values[sources == target] = 0
        return values


class ArrayHeuristic(Heuristic):
    """Adapt numerical vertex scoring to the production engine's word-node interface."""

    def __init__(
        self, predict: Callable[[np.ndarray, int], np.ndarray], word_ids: dict[str, int]
    ) -> None:
        """Store CPU predictions and the exported word mapping without database access."""
        super().__init__(is_admissible=False)
        self.predict, self.word_ids = predict, word_ids

    async def bind_target(
        self,
        target: SearchNode,
        session: AsyncSession,
        edge_constraints: EdgeConstraints,
    ) -> TargetBoundScorer:
        """Bind a root ID while leaving masks inside the prepared numerical predictor."""
        target_id = self.word_ids[target.word]

        async def score(nodes: Collection[SearchNode]) -> NodeScores:
            """Return one remaining-distance estimate for each discovered path."""
            selected = list(nodes)
            values = self.predict(
                np.array(
                    [self.word_ids[node.word] for node in selected], dtype=np.int64
                ),
                target_id,
            )
            return dict(zip(selected, map(float, values)))

        return score


async def search_case(
    graph,
    words: list[str],
    word_ids: dict[str, int],
    source: int,
    target: int,
    heuristic,
    budget: int,
    mode: str,
    seconds: float,
) -> dict[str, object]:
    """Use the production search engine with memory edges, budgets and an exact oracle.

    The cost ceiling follows the expansion budget rather than silently excluding
    routes longer than seven moves. Collide uses the real two-outgoing-lane search.
    """
    # Share one time and expansion budget across all lanes of this query.
    started = time.perf_counter()
    expanded = 0

    async def read_links(requested):
        """Return legal graph edges while enforcing one shared operation budget."""
        nonlocal expanded
        remaining = max(0, budget - expanded)
        selected = requested[:remaining]
        if time.perf_counter() - started >= seconds:
            return {}, True
        expanded += len(selected)
        edges = {
            word: tuple(
                SearchEdge(words[node])
                for node in graph.neighbors(word_ids[word], mode="out")
            )
            for word in selected
        }
        return edges, len(selected) < len(requested)

    # Use the production engine with a ceiling above the allowed expansions.
    scorer = AStarScorer(ArrayHeuristic(heuristic, word_ids))
    search = GeneralizedShortestPathSearch(scorer=scorer, max_cost=budget + 1)
    roots = NodePair(SearchNode(words[source], 0, 0), SearchNode(words[target], 0, 0))
    async with AsyncSession() as session:
        target_scores = await scorer.bind_target(
            roots.target, session, EdgeConstraints()
        )
        if mode == "regular":
            solution = await search._search_regular(
                roots.start, words[target], read_links, target_scores
            )
            length = len(solution.path) - 1 if solution else None
        else:
            source_scores = await scorer.bind_target(
                roots.start, session, EdgeConstraints()
            )
            solution = await search._search_collide(
                roots, read_links, target_scores, source_scores
            )
            length = solution.start.depth + solution.target.depth if solution else None
    return {
        "success": solution is not None,
        "length": length,
        "expansions": expanded,
        "seconds": time.perf_counter() - started,
    }


def route_report(
    candidates: list[Candidate],
    root: Path,
    graph_dir: Path,
    embeddings_path: Path,
    partition: int,
    output: Path,
    budget: int,
    modes: tuple[str, ...] = ("regular",),
    fresh: Path | None = None,
) -> pl.DataFrame:
    """Compare fixed cases under identical budgets, with exact directed/meeting labels."""
    output.mkdir(parents=True, exist_ok=True)
    # Fresh assessment has independent case IDs and target words.
    config = json.loads(
        ((fresh if fresh else root / "data") / "inputs.json").read_text()
    )
    cases = [RuleCase.model_validate(case) for case in config["cases"]]
    known = root / "data/training"
    metadata = torch.load(known / "examples.pt", weights_only=True)
    splits = torch.load(candidates[0].directory / "split_indices.pt", weights_only=True)
    goals = metadata["node_pairs"][splits[partition], 1].unique()
    selected_cases = [
        case
        for case in cases
        if case.stage == ("validation" if partition == 1 else "test")
        or (
            case.stage == "training"
            and (case.identifier < 8 or case.identifier % 8 == 0)
        )
    ]
    if fresh:
        selected_cases = cases
    nodes = pl.read_parquet(graph_dir / "wiktionary_nodes.parquet").sort("node_id")
    words = nodes["word"].to_list()
    word_ids = dict(zip(words, range(len(words))))
    embeddings = np.load(embeddings_path, mmap_mode="r")
    frames = []
    for case in selected_cases:
        path = output / f"case-{case.identifier}.parquet"
        if path.exists():
            frames.append(pl.read_parquet(path))
            continue
        stage = (
            "training"
            if case.stage == "training"
            else ("validation" if partition == 1 else "test")
        )
        directory = root / "data" / stage
        if fresh:
            directory = fresh / "test"
        rows = torch.load(directory / "examples.pt", weights_only=True)
        labels = torch.load(directory / "dataset.pt", mmap=True, weights_only=True)[
            "labels"
        ]
        selected = rows["profile_ids"] == case.identifier
        if not fresh:
            selected &= torch.isin(rows["node_pairs"][:, 1], goals)
        selected = selected.nonzero().flatten()
        # Sample distinct pairs across target words, keeping random and hard groups identifiable.
        queries, used = [], set()
        counts = (4, 4, 2) if budget < 500 else (8, 8, 4)
        rng = np.random.default_rng(6251 + case.identifier)
        for cohort, reachable, count in (
            (0, True, counts[0]),
            (1, True, counts[1]),
            (0, False, counts[2]),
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
        # Exact reference answers use the same legal links supplied to search.
        graph = load_network(case.constraints, graph_dir)
        oracles = {}
        for (source, target), row in queries:
            regular = float(labels[row])
            distances = np.asarray(
                graph.distances(source=[source, target], mode="out"), dtype=np.float32
            )
            meeting = float((distances[0] + distances[1]).min())
            oracles[(source, target)] = {
                "regular": regular,
                "collide": meeting if np.isfinite(meeting) else -1,
            }
        records = []
        # Uniform-cost search is an unlearned control under the same expansion budget.
        scorers: list[tuple[str, Callable[[np.ndarray, int], np.ndarray]]] = [
            (
                "breadth-first",
                lambda sources, target: np.zeros(len(sources), dtype=np.float32),
            )
        ]
        scorers.extend(
            (
                candidate.directory.name,
                IdHeuristic(
                    candidate, root / "data/tables", embeddings, case.constraints
                ),
            )
            for candidate in candidates
        )
        for name, scorer in scorers:
            for mode in modes:
                for (source, target), row in queries:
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
                        )
                    )
                    exact = oracles[(source, target)][mode]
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
                        mode=mode,
                        source=source,
                        target=target,
                        exact=exact,
                        reachable=exact >= 0,
                        cohort=int(rows["kinds"][row]),
                        extra_moves=(result["length"] - exact)
                        if result["success"] and exact >= 0
                        else None,
                    )
                    records.append(result)
        del scorers
        frame = pl.DataFrame(records)
        frame.write_parquet(path)
        frames.append(frame)
        print(f"Route case {case.identifier} complete at budget {budget}.", flush=True)
    # Give each rule case equal weight when combining successful-search fractions.
    results = pl.concat(frames, how="diagonal_relaxed")
    results.write_parquet(output / "queries.parquet")
    grouped = (
        results.filter(pl.col("reachable"))
        .group_by("model", "scope", "mode", "case")
        .agg(
            pl.col("success").mean().alias("success_rate"),
            pl.col("extra_moves").mean(),
            (pl.col("seconds").quantile(0.95) * 1000).alias("p95_ms"),
            pl.len().alias("reachable_queries"),
        )
    )
    grouped.write_csv(output / "by-case.csv")
    summary = (
        grouped.group_by("model", "scope", "mode")
        .agg(
            pl.col("success_rate").mean(),
            pl.col("p95_ms").mean(),
            pl.col("extra_moves").mean(),
            pl.col("reachable_queries").sum(),
        )
        .sort("success_rate", descending=True)
    )
    summary.write_csv(output / "summary.csv")
    plot_searches(grouped, output / "search-comparison.png")
    return summary


def plot_searches(cases: pl.DataFrame, path: Path) -> None:
    """Show search success variation across rule cases and mean CPU latency per model.

    Error bars span the 10th to 90th percentiles across rule cases. They describe
    variation between settings, rather than confidence in a population mean.
    """
    import matplotlib.pyplot as plt

    groups = cases.select("scope", "mode").unique(maintain_order=True).rows()
    figure, axes = plt.subplots(
        len(groups), 2, figsize=(13, 4 * len(groups)), squeeze=False
    )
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
