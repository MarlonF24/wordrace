"""Start the WordRace search API or compare algorithms on a saved set of races.

Run python -m search_agent.main from apps with serve or benchmark. Importing
this module registers the commands without starting either operation."""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from search_agent.environment import ENV
from search_agent.search.benchmark import (
    BenchmarkPreset,
    BenchmarkSettings,
    run_configured_benchmark,
)

cli = typer.Typer(no_args_is_help=True)
"""Typer command-line application exposing this module's commands."""


@cli.command()
def serve() -> None:
    """Start the WordRace search API on the host and port set by API_HOST and API_PORT."""
    uvicorn.run("search_agent.api:app", host=ENV.api_host, port=ENV.api_port)


@cli.command()
def benchmark(
    cases: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="JSON file of word pairs, game modes and rules to try.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            file_okay=False,
            help="Directory where queries.parquet and summary.csv will be replaced.",
        ),
    ],
    algorithm: Annotated[
        list[BenchmarkPreset] | None,
        typer.Option(
            help="Repeat to compare several algorithms. Defaults to the one configured for the API."
        ),
    ] = None,
    max_expansions: Annotated[
        int | None,
        typer.Option(
            min=0,
            help="Maximum words to read links for across both sides of each search.",
        ),
    ] = None,
    timeout_seconds: Annotated[
        float | None,
        typer.Option(min=0, help="Seconds allowed for each search after setup."),
    ] = None,
) -> None:
    """Run the searches listed in --cases and write queries.parquet and summary.csv to --output.

    Omit either limit to use its value from the API configuration.
    The igraph algorithm ignores both limits. Only learned search loads a model.
    """
    # Resolve the deployment's uniform-cost name to the array benchmark preset.
    default: BenchmarkPreset = (
        BenchmarkPreset.ARRAY
        if ENV.search_algorithm == "uniform_cost"
        else BenchmarkPreset(ENV.search_algorithm)
    )
    settings = BenchmarkSettings(
        cases=cases,
        output=output,
        algorithms=tuple(algorithm or [default]),
        max_expansions=max_expansions,
        timeout_seconds=timeout_seconds,
    )

    # Report completion only after both output files have been written.
    rows = asyncio.run(run_configured_benchmark(settings))
    typer.echo(f"Wrote {len(rows)} query measurements to {output}.")


if __name__ == "__main__":
    cli()
