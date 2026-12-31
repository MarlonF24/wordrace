"""Train each model in a separate process and package the selected models.

The package records how to search with that model and which graph files it
needs. Creating the package leaves the running search API unchanged.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from search_agent.search.graph.artifacts import (
    GRAPH_IDENTITY_FILENAME,
    GRAPH_NODES_FILENAME,
)

from ..artifacts import (
    freeze_json,
    sha256_file,
)
from ..evaluation.search_evaluation import (
    EvaluationCandidate,
    load_candidate,
)
from ..serving.config import (
    TABLES_DIRECTORY,
    SavedFile,
    ServingManifest,
)
from ..training.fit import (
    FitRecipe,
)


def execute(recipe: FitRecipe, root: Path) -> EvaluationCandidate:
    """Run a saved immutable recipe in a subprocess so fit memory is released afterward."""
    # Freeze the exact recipe before launching a memory-isolated training process.
    name = recipe.settings.output_dir.name
    recipe_path = (
        root / "recipes" / f"{recipe.settings.output_dir.parent.name}-{name}.json"
    )
    freeze_json(recipe_path, recipe.model_dump_json(indent=2))

    # Keep training output in the model's log, including errors from failed runs.
    started = time.monotonic()
    print(f"Starting {name}", flush=True)
    with (root / f"{name}.log").open("a") as log:
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "search_agent.search.generalised_search.scoring.heuristic.learned.training.fit",
                "--recipe",
                str(recipe_path),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    # Record failures before raising so the run history includes unsuccessful fits.
    report = {
        "trial": name,
        "seconds": time.monotonic() - started,
        "return_code": process.returncode,
    }
    with (root / "fit-status.jsonl").open("a") as stream:
        stream.write(json.dumps(report) + "\n")
    print(json.dumps(report), flush=True)
    process.check_returncode()
    return load_candidate(recipe.settings.output_dir)


def export_candidate(
    candidate: EvaluationCandidate,
    graph_dir: Path,
    tables_source: Path,
    output: Path,
) -> None:
    """Save a model with the search settings it used during assessment.

    Copy the model and vocabulary. Hard-link the larger tables, which must
    be on the same filesystem as the output and stay unchanged after export.
    """
    # The word numbers in the model's tables refer to this particular vocabulary.
    output.mkdir(parents=True, exist_ok=True)
    model_filename = "model" + candidate.weights.suffix
    shutil.copyfile(candidate.directory / candidate.weights, output / model_filename)
    for filename in (GRAPH_NODES_FILENAME, GRAPH_IDENTITY_FILENAME):
        shutil.copyfile(graph_dir / filename, output / filename)

    # Skip optional tables when the model never reads those measurements.
    tables = output / TABLES_DIRECTORY
    if not tables.exists():
        features = candidate.features
        unused_tables: list[str] = []
        if not features or not features.relation_histograms:
            unused_tables.append("relations")
        if not features or not features.witness_references:
            unused_tables.append("paths")
        shutil.copytree(
            tables_source,
            tables,
            copy_function=os.link,
            ignore=shutil.ignore_patterns(*unused_tables),
        )

    # Fingerprint numerical assets so serving detects changed or incomplete downloads.
    files = tuple(
        SavedFile(path=path.relative_to(output), sha256=sha256_file(path))
        for path in sorted(tables.rglob("*"))
        if path.suffix in {".npy", ".npz", ".json"}
    )
    manifest = ServingManifest(
        model=SavedFile(
            path=Path(model_filename), sha256=sha256_file(output / model_filename)
        ),
        nodes=SavedFile(
            path=Path(GRAPH_NODES_FILENAME),
            sha256=sha256_file(output / GRAPH_NODES_FILENAME),
        ),
        tables=files,
        features=candidate.features,
        search=candidate.search,
    )
    (output / "serving.json").write_text(manifest.model_dump_json(indent=2))
    for filename in ("config.json", "identity.json"):
        shutil.copyfile(candidate.directory / filename, output / filename)
    (output / "inference.json").write_text(candidate.model_dump_json(indent=2))
