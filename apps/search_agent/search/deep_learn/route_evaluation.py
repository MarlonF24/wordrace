"""Compare offline searches using the same graph, endpoints and resource budgets.

These measurements include pair-feature lookup and CPU model scoring, but exclude
HTTP, database access and graph loading. The compiled igraph reference is timed
separately without an expansion limit. Learned reachability never prunes a route.
The named collide profiles here restrict legal POS tags. The evaluated objective
is directed start-to-target search, not the two-outgoing-lane meeting objective.
"""

from __future__ import annotations

import heapq
import itertools
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import igraph as ig
import numpy as np
import polars as pl
import torch

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.cost_model import (
    build_cost_features,
)
from search_agent.search.deep_learn.graph_features import (
    LOCAL_PAIR_WIDTH,
    GraphFeatureIndex,
    landmarks_from_width,
)
from search_agent.search.deep_learn.models import ExperimentModel
from search_agent.search.deep_learn.tree_baseline import TreeBundle

type Heuristic = Callable[[np.ndarray, int], np.ndarray]

# Failed queries have null lengths, and the compiled reference has null work counts.
# Fix these types before the first successful query appears in a checkpoint table.
ROUTE_RESULT_SCHEMA = {
    "profile": pl.String,
    "case": pl.Int64,
    "source": pl.Int64,
    "target": pl.Int64,
    "exact": pl.Float64,
    "cohort": pl.Int64,
    "algorithm": pl.String,
    "budget": pl.Int64,
    "status": pl.String,
    "length": pl.Int64,
    "expansions": pl.Int64,
    "scored": pl.Int64,
    "seconds": pl.Float64,
}


@dataclass(frozen=True)
class RouteOutcome:
    """Describe one bounded search without confusing budget exhaustion with no route.

    Attributes:
        status: Success, a proven exhausted frontier, expansion-limit exhaustion,
            or a soft deadline checked between node expansions.
        path: Exported vertex IDs including both endpoints. Empty on failure.
        expansions: Number of popped vertices whose outgoing links were inspected,
            including repeat inspections after a better path reopens a vertex.
        scored: Number of candidate states passed to the heuristic.
        seconds: Query wall time including lookup, queue management and inference.
    """

    status: Literal["success", "exhausted", "expansion_limit", "time_limit"]
    path: tuple[int, ...]
    expansions: int
    scored: int
    seconds: float


def bounded_search(
    graph: ig.Graph,
    source: int,
    target: int,
    heuristic: Heuristic,
    expansion_budget: int,
    seconds_budget: float,
    weight: float = 1.0,
    certificate: GraphFeatureIndex | None = None,
) -> RouteOutcome:
    """Run A* with reopening, FIFO priority ties, and explicit termination reasons.

    Args:
        graph: Unweighted directed graph with stable vertex IDs.
        source: Initial vertex ID.
        target: Destination vertex ID.
        heuristic: Batched remaining-distance estimates. Zero produces breadth-first
            traversal through the same heap-based engine. ALT yields admissible A*.
        expansion_budget: Maximum outgoing-neighbour inspections, excluding the goal.
        seconds_budget: Positive soft deadline in seconds, checked between expansions.
        weight: Multiplier of the heuristic in g + weight*h. Learned estimates and
            weights above one have no shortest-path guarantee.
        certificate: Optional exact-profile landmark index for safe negative proofs.

    Returns:
        Status, valid route if found, work counts and complete query time. No cost
        cap is applied, so long routes are not silently called unreachable.
    """
    # Keep query time separate from graph/model construction and untimed warmup.
    if expansion_budget < 1 or seconds_budget <= 0 or weight < 0:
        raise ValueError("Search budgets must be positive and weight nonnegative.")
    started = time.perf_counter()
    if source == target:
        return RouteOutcome("success", (source,), 0, 0, time.perf_counter() - started)
    # A missing outgoing or incoming edge proves failure before any model scoring.
    if graph.degree(source, mode="out") == 0 or graph.degree(target, mode="in") == 0:
        return RouteOutcome("exhausted", (), 0, 0, time.perf_counter() - started)
    if (
        certificate is not None
        and certificate.proves_unreachable(np.asarray([source]), target)[0]
    ):
        return RouteOutcome("exhausted", (), 0, 0, time.perf_counter() - started)
    serial = itertools.count()
    initial = float(heuristic(np.asarray([source]), target)[0])
    if not np.isfinite(initial):
        raise ValueError("The initial heuristic estimate must be finite.")
    queue = [(weight * max(0, initial), next(serial), 0, source)]
    distances, parents = {source: 0}, {}
    expansions, scored = 0, 1
    status: Literal["exhausted", "expansion_limit", "time_limit"] = "exhausted"

    # Discard stale paths. A genuinely better path can reopen a previously expanded word.
    while queue:
        _, _, distance, node = heapq.heappop(queue)
        if distance != distances[node]:
            continue
        if node == target:
            path = [node]
            while path[-1] != source:
                path.append(parents[path[-1]])
            return RouteOutcome(
                "success",
                tuple(reversed(path)),
                expansions,
                scored,
                time.perf_counter() - started,
            )
        if expansions >= expansion_budget:
            status = "expansion_limit"
            break
        if time.perf_counter() - started >= seconds_budget:
            status = "time_limit"
            break

        # Score only newly improved neighbours, preserving the graph's stable ordering.
        expansions += 1
        next_distance = distance + 1
        neighbours = np.asarray(
            [
                child
                for child in graph.neighbors(node, mode="out")
                if next_distance < distances.get(child, float("inf"))
            ],
            dtype=np.int64,
        )
        if certificate is not None and len(neighbours):
            neighbours = neighbours[~certificate.proves_unreachable(neighbours, target)]
        if not len(neighbours):
            continue
        estimates = np.asarray(heuristic(neighbours, target))
        if estimates.shape != neighbours.shape or not np.isfinite(estimates).all():
            raise ValueError("Heuristic must return one finite estimate per candidate.")
        scored += len(neighbours)
        for child, estimate in zip(neighbours, estimates, strict=True):
            child = int(child)
            distances[child], parents[child] = next_distance, node
            heapq.heappush(
                queue,
                (
                    next_distance + weight * max(0, float(estimate)),
                    next(serial),
                    next_distance,
                    child,
                ),
            )
    return RouteOutcome(status, (), expansions, scored, time.perf_counter() - started)


class ModelHeuristic:
    """Prepare rule masks once and batch candidate scoring on the CPU.

    Attributes:
        model: Experimental neural bundle in evaluation mode on the CPU, or a
            fitted tree bundle using the same feature assembly.
        index: Exact-profile index used by training, including landmark ordering.
        embeddings: Matrix of archived language vectors indexed by graph vertex ID.
        field_mask: Enabled dictionary fields in enum declaration order.
        pos_mask: Enabled contextual POS tags in enum declaration order.
        constraints: Rules encoded by these masks and the supplied graph index.
        batch_size: Maximum candidate rows scored in one forward pass.
        reachability_penalty: Additional move units multiplied by the predicted
            probability of unreachability. Zero uses distance alone. This is a
            soft priority penalty and never removes a legal candidate.
    """

    def __init__(
        self,
        model: ExperimentModel | TreeBundle,
        index: GraphFeatureIndex,
        embeddings: np.ndarray,
        constraints: EdgeConstraints,
        batch_size: int = 512,
        reachability_penalty: float = 0.0,
    ) -> None:
        """Bind a loaded model to the graph and vector snapshot it was trained with."""
        self.model, self.index, self.embeddings, self.constraints = (
            model,
            index,
            embeddings,
            constraints,
        )
        self.field_mask = np.asarray(
            [
                field in constraints.available_lexical_fields
                for field in SelectableLexicalKey
            ],
            dtype=np.float32,
        )
        self.pos_mask = np.asarray(
            [pos in constraints.available_pos for pos in WinkPosTag], dtype=np.float32
        )
        self.batch_size = batch_size
        self.reachability_penalty = reachability_penalty

    @torch.inference_mode()
    def __call__(self, sources: np.ndarray, target: int) -> np.ndarray:
        """Score finite-vector candidates. Use ALT for words without stored vectors.

        Source/target identity comes directly from vertex IDs. A missing vector never
        removes a legal move, and a learned negative reachability score never prunes it.
        """
        # Missing language vectors have a deterministic topology-only fallback.
        result = self.index.lower_bound(sources, target)
        valid = np.isfinite(self.embeddings[sources]).all(axis=1)
        if not np.isfinite(self.embeddings[target]).all():
            return result
        for positions in np.array_split(
            np.flatnonzero(valid),
            max(1, (int(valid.sum()) + self.batch_size - 1) // self.batch_size),
        ):
            if not len(positions):
                continue
            nodes = sources[positions]
            pairs = np.column_stack((nodes, np.full(len(nodes), target)))
            values = build_cost_features(
                self.embeddings[nodes],
                self.embeddings[pairs[:, 1]],
                self.constraints.lemmatized,
                self.field_mask,
                self.pos_mask,
            )
            width = (
                self.model.settings.structural_width
                if isinstance(self.model, ExperimentModel)
                else self.model.structural_width
            )
            if width:
                if width == LOCAL_PAIR_WIDTH:
                    extra = self.index.pairs(pairs, 8)[:, :LOCAL_PAIR_WIDTH]
                else:
                    extra = self.index.pairs(pairs, landmarks_from_width(width))
                values = torch.cat((values, torch.from_numpy(extra)), dim=1)
            prediction = (
                self.model(values)
                if isinstance(self.model, ExperimentModel)
                else self.model.predict(values.numpy())
            )
            result[positions] = prediction.cost.numpy().clip(
                0
            ) + self.reachability_penalty * (
                1 - prediction.reachable_logit.sigmoid().numpy()
            )
        # Every heuristic must agree that reaching the destination requires no moves.
        result[sources == target] = 0
        return result


def benchmark_routes(
    graph: ig.Graph,
    cases: Sequence[tuple[int, int, float, int]],
    heuristics: dict[str, Heuristic],
    budgets: Sequence[int],
    seconds_budget: float,
    profile: str,
    output: Path,
    certificate: GraphFeatureIndex,
) -> pl.DataFrame:
    """Write query-level comparisons with cohort IDs and exact route lengths.

    Cases contain source ID, target ID, exact distance (-1 for unreachable), and
    source-cohort code from ExampleMetadata.kinds. All candidates share the heap
    search engine. Igraph's unrestricted compiled search is a separate reference.
    Completed query rows are saved after each case so failures preserve evidence.
    """
    rows = []
    # Warm model kernels independently of measured cases and candidate ordering.
    if cases:
        source, target, _, _ = cases[0]
        for heuristic in heuristics.values():
            heuristic(np.asarray([source]), target)
    for case_index, (source, target, exact, kind) in enumerate(cases):
        # Time production's compiled shortest-path primitive without a Python expansion cap.
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            path = graph.get_shortest_paths(
                source, to=target, mode="out", output="vpath"
            )[0]
        elapsed = time.perf_counter() - started
        if bool(path) != (exact >= 0) or (path and len(path) - 1 != exact):
            raise ValueError("Benchmark label disagrees with the exact filtered graph.")
        common = {
            "profile": profile,
            "case": case_index,
            "source": source,
            "target": target,
            "exact": exact,
            "cohort": kind,
        }
        rows.append(
            common
            | {
                "algorithm": "igraph-exact",
                "budget": 0,
                "status": "success" if path else "exhausted",
                "length": len(path) - 1 if path else None,
                "expansions": None,
                "scored": None,
                "seconds": elapsed,
            }
        )

        # Rotate execution order deterministically to reduce systematic warm-cache advantage.
        names = list(heuristics)
        names = names[case_index % len(names) :] + names[: case_index % len(names)]
        for budget in budgets:
            for name in names:
                result = bounded_search(
                    graph,
                    source,
                    target,
                    heuristics[name],
                    budget,
                    seconds_budget,
                    certificate=certificate if name == "alt-certified" else None,
                )
                if result.path and (
                    result.path[0] != source
                    or result.path[-1] != target
                    or any(
                        not graph.are_adjacent(left, right)
                        for left, right in itertools.pairwise(result.path)
                    )
                ):
                    raise ValueError(
                        "Search returned a path containing an illegal move."
                    )
                rows.append(
                    common
                    | {
                        "algorithm": name,
                        "budget": budget,
                        "status": result.status,
                        "length": len(result.path) - 1 if result.path else None,
                        "expansions": result.expansions,
                        "scored": result.scored,
                        "seconds": result.seconds,
                    }
                )
        pl.DataFrame(rows, schema=ROUTE_RESULT_SCHEMA).write_parquet(output)
    return pl.DataFrame(rows, schema=ROUTE_RESULT_SCHEMA)


def summarize_routes(rows: pl.DataFrame) -> pl.DataFrame:
    """Aggregate actual query outcomes separately for each profile and source cohort."""
    # Reachable success and excess route length exclude genuinely unreachable queries.
    return (
        rows.with_columns(
            (pl.col("exact") >= 0).alias("reachable"),
            ((pl.col("status") == "success") & (pl.col("exact") >= 0)).alias("solved"),
            (pl.col("length") - pl.col("exact")).alias("extra_moves"),
        )
        .group_by("profile", "cohort", "algorithm", "budget")
        .agg(
            pl.len().alias("cases"),
            pl.col("reachable").sum().alias("reachable_cases"),
            pl.col("solved").sum().alias("solved"),
            (pl.col("solved").sum() / pl.col("reachable").sum().clip(1)).alias(
                "success_rate"
            ),
            (1000 * pl.col("seconds").median()).alias("p50_ms"),
            (1000 * pl.col("seconds").quantile(0.95)).alias("p95_ms"),
            pl.col("expansions").mean().alias("mean_expansions"),
            pl.col("extra_moves").mean().alias("mean_extra_moves"),
            (pl.col("status") == "time_limit").sum().alias("timeouts"),
        )
        .sort("profile", "cohort", "budget", "algorithm")
    )
