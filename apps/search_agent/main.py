"""Serve the search API or benchmark explicitly selected implementations."""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from search_agent.environment import ENV
from search_agent.search.benchmark import (
    BenchmarkSettings,
    ConfiguredAlgorithm,
    run_configured_benchmark,
)

cli = typer.Typer(no_args_is_help=True)
"""Typer command-line application exposing this module's commands."""


@cli.command()
def serve() -> None:
    """Load the configured backend when the API's lifespan begins."""
    uvicorn.run("search_agent.api:app", host=ENV.api_host, port=ENV.api_port)


@cli.command()
def benchmark(
    cases: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option(file_okay=False)],
    algorithm: Annotated[list[ConfiguredAlgorithm] | None, typer.Option()] = None,
    max_expansions: Annotated[int | None, typer.Option(min=0)] = None,
    timeout_seconds: Annotated[float | None, typer.Option(min=0)] = None,
) -> None:
    """Measure frozen queries and write queries.parquet and summary.csv.

    Repeating --algorithm compares selected backends. Omitted algorithms and
    limits use production configuration. Models load only when learned is selected.
    """
    # Resolve the deployment's uniform-cost name to the array benchmark preset.
    default: ConfiguredAlgorithm = (
        ConfiguredAlgorithm.ARRAY
        if ENV.search_algorithm == "uniform_cost"
        else ConfiguredAlgorithm(ENV.search_algorithm)
    )
    settings = BenchmarkSettings(
        cases=cases,
        output=output,
        algorithms=tuple(algorithm or [default]),
        max_expansions=max_expansions,
        timeout_seconds=timeout_seconds,
    )
    rows = asyncio.run(run_configured_benchmark(settings))
    typer.echo(f"Wrote {len(rows)} query measurements to {output}.")


if __name__ == "__main__":
    cli()
