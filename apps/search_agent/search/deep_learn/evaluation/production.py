"""Measure one serving bundle on the production CPU with read-only live database queries.

Run this entry point in a separate resource-limited container. It loads the normal
serving predictor and search_collide policies, validates returned links, samples graph
snapshot parity and records actual request latency. It does not publish a model or
modify the running application.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.db import ASYNC_ENGINE, ASYNC_SESSION_MAKER
from search_agent.search.contracts import (
    CollideSearchResult,
    EdgeConstraints,
    RegularSearchResult,
)
from search_agent.search.deep_learn.features.rules import allowed_tags
from search_agent.search.deep_learn.serving.config import ServingManifest
from search_agent.search.deep_learn.serving.predictor import LearnedCostPredictor
from search_agent.search.learned_search import build_learned_search
from search_agent.search.search import get_links

logger = logging.getLogger(__name__)


class ProductionCase(BaseModel):
    """Describe one frozen validation query used for the production resource check.

    Attributes:
        start: Source dictionary word.
        target: Fixed destination or second Collide root.
        mode: Directed destination search_collide or common-descendant search_collide.
        constraints: Dictionary fields, contextual POS and word-form selection.
        exact: Offline exact cost, with -1 for unreachable pairs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    start: str
    target: str
    mode: Literal["regular", "collide"]
    constraints: EdgeConstraints
    exact: float


class QueryMeasurement(ProductionCase):
    """Record one timed outcome, retaining failures in the report population."""

    elapsed_seconds: float
    success: bool
    legal: bool
    error: str | None
    result: RegularSearchResult | CollideSearchResult | None


class ProductionReport(BaseModel):
    """Summarize startup, query outcomes and snapshot agreement on one host.

    Attributes:
        load_seconds: Time to validate and load the serving package.
        queries: Timed outcomes including failed and timed-out operations.
        snapshot_mismatches: Sampled source/rule sets differing from the live database.
        peak_rss_mib: Peak resident process memory in this execution.
        validation_pass: Input parity and legal-result checks passed without infrastructure errors.
            Search success rates still require separate quality interpretation.
    """

    load_seconds: float
    queries: list[QueryMeasurement] = Field(default_factory=list)
    snapshot_mismatches: int = 0
    peak_rss_mib: float = 0
    validation_pass: bool = False


class ProductionSettings(BaseSettings):
    """Locate a bundle, fixed queries and the resource-check report.

    Attributes:
        manifest: Checksummed serving manifest for one fitted model and its policies.
        cases: JSON array of ProductionCase objects, selected before this check.
        output: JSON report path, including any query failure or snapshot mismatch.
        expansions: Maximum expanded words per query across both lanes.
        seconds: Cooperative traversal timeout passed to the public search method.
            Target preparation and synchronous work can increase elapsed_seconds.
            The search returns its best result when its own traversal timeout expires.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    manifest: Path
    cases: Path
    output: Path
    expansions: NonNegativeInt = 256
    seconds: NonNegativeFloat = 3


async def measure(settings: ProductionSettings) -> None:
    """Load one bundle, execute legal live queries and record process memory/latency."""
    started = time.perf_counter()
    predictor = LearnedCostPredictor.load(settings.manifest, torch.device("cpu"))
    algorithm = build_learned_search(
        predictor,
        ServingManifest.model_validate_json(settings.manifest.read_text()).search,
    )
    report = ProductionReport(load_seconds=time.perf_counter() - started)
    cases = [
        ProductionCase.model_validate(case)
        for case in json.loads(settings.cases.read_text())
    ]

    # The tagged snapshot supplies a cheap independent check of selected live link sets.
    tables = settings.manifest.parent / "tables/tagged"
    offsets, neighbours, tags = (
        np.load(tables / f"out_{name}.npy", mmap_mode="r")
        for name in ("offsets", "neighbours", "tags")
    )
    words = [""] * len(predictor.feature_lookup.word_ids)
    for word, vertex in predictor.feature_lookup.word_ids.items():
        words[vertex] = word
    for case in cases:
        async with ASYNC_SESSION_MAKER() as session:
            live = await get_links({case.start}, session, case.constraints)
        vertex = predictor.feature_lookup.word_ids.get(case.start)
        expected = set()
        if vertex is not None:
            section = slice(offsets[vertex], offsets[vertex + 1])
            selected = neighbours[section][
                allowed_tags(case.constraints)[tags[section]]
            ]
            expected = {words[int(node)] for node in selected}
        actual = {edge.target for edge in live.get(case.start, ())}
        report.snapshot_mismatches += int(expected != actual)

        # Query errors remain explicit outcomes rather than disappearing from latency statistics.
        started = time.perf_counter()
        result, error = None, None
        try:
            operation = (
                algorithm.regular.search_regular
                if case.mode == "regular"
                else algorithm.collide.search_collide
            )
            result = await operation(
                case.start,
                case.target,
                case.constraints,
                settings.expansions,
                timeout_seconds=settings.seconds,
            )
        except Exception as exception:
            error = type(exception).__name__
            logger.exception(
                "Production benchmark query failed for %s search", case.mode
            )
        elapsed = time.perf_counter() - started
        valid = True
        if result is not None:
            paths = [result.start_path]
            if isinstance(result, CollideSearchResult):
                paths.append(result.target_path)
            sources = {word for path in paths for word in path[:-1]}
            async with ASYNC_SESSION_MAKER() as session:
                edges = await get_links(sources, session, case.constraints)
            valid = all(
                right in {edge.target for edge in edges.get(left, ())}
                for path in paths
                for left, right in pairwise(path)
            )
        report.queries.append(
            QueryMeasurement(
                **case.model_dump(),
                elapsed_seconds=elapsed,
                success=result is not None,
                legal=valid,
                error=error,
                result=result,
            )
        )

    # VmHWM describes this program, independent of any parent process's earlier peak.
    status = dict(
        line.split(":", 1)
        for line in Path("/proc/self/status").read_text().splitlines()
    )
    report.peak_rss_mib = int(status["VmHWM"].split()[0]) / 1024
    report.validation_pass = report.snapshot_mismatches == 0 and all(
        row.legal and row.error in {None, "TimeoutError"} for row in report.queries
    )
    settings.output.write_text(report.model_dump_json(indent=2))
    await ASYNC_ENGINE.dispose()
    print(report.model_dump_json(exclude={"queries"}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    asyncio.run(measure(CliApp.run(ProductionSettings)))
