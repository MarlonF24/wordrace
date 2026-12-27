"""Execute frozen fit recipes and package selected models with their required assets."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from search_agent.search.contracts import SearchPolicies
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    freeze_json,
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.search import (
    Candidate,
    load_candidate,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.serving.config import (
    SavedFile,
    ServingManifest,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.fit import (
    FitRecipe,
)


def execute(recipe: FitRecipe, root: Path) -> Candidate:
    """Run a saved immutable recipe in a subprocess so fit memory is released afterward."""
    # Freeze the exact recipe before launching a memory-isolated training process.
    name = recipe.settings.output_dir.name
    recipe_path = (
        root / "recipes" / f"{recipe.settings.output_dir.parent.name}-{name}.json"
    )
    freeze_json(recipe_path, recipe.model_dump_json(indent=2))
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
    candidate: Candidate,
    inputs: Path,
    tables_source: Path,
    policies: SearchPolicies,
    output: Path,
) -> None:
    """Package one fixed-seed candidate with general assets, never a rule catalogue."""
    # Package one network with the word mapping and shared tables it consumes.
    output.mkdir(parents=True, exist_ok=True)
    model_filename = "model" + candidate.weights.suffix
    shutil.copyfile(candidate.directory / candidate.weights, output / model_filename)
    shutil.copyfile(
        inputs / "resources/graph/nodes.parquet",
        output / "nodes.parquet",
    )
    shutil.copyfile(inputs / "resources/graph/graph.json", output / "graph.json")
    tables = output / "tables"
    if not tables.exists():
        shutil.copytree(
            tables_source,
            tables,
            copy_function=os.link,
            ignore=shutil.ignore_patterns(
                *(
                    ["relations"]
                    if not (
                        candidate.features and candidate.features.relation_histograms
                    )
                    else []
                ),
                *(
                    ["paths"]
                    if not (
                        candidate.features and candidate.features.witness_references
                    )
                    else []
                ),
            ),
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
            path=Path("nodes.parquet"), sha256=sha256_file(output / "nodes.parquet")
        ),
        tables=files,
        features=candidate.features,
        search=policies,
    )
    (output / "serving.json").write_text(manifest.model_dump_json(indent=2))
    for filename in ("config.json", "identity.json"):
        shutil.copyfile(candidate.directory / filename, output / filename)
    (output / "inference.json").write_text(
        candidate.model_copy(update={"search": policies}).model_dump_json(indent=2)
    )
