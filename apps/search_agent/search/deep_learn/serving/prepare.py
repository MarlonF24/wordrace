"""Package a trained graph model with the lookup arrays used to create its inputs.

Run preparation on a machine holding the training data. Serving needs only the
resulting directory. Preparation does not build a graph or change training runs.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.features.graph import (
    LOCAL_PAIR_WIDTH,
    GraphFeatureIndex,
    landmarks_from_width,
)
from search_agent.search.deep_learn.features.schema import InputSchema
from search_agent.search.deep_learn.models.bundles import export_model, load_model
from search_agent.search.deep_learn.serving.config import (
    GraphProfile,
    SavedFile,
    ServingManifest,
)
from search_agent.search.deep_learn.training.config import ExperimentIdentity
from search_agent.search.profiles import game_profiles


class PreparationSettings(BaseSettings):
    """Select a trained run, its original graph inputs and an empty output directory.

    Attributes:
        run_dir: Run containing candidate_model.pt and identity.json.
        dataset_dir: Completed data.route_examples output with inputs.json, examples.pt,
            the model's graph sidecar and one index.npz per profile.
        nodes: Node Parquet matching the dataset's recorded node-file hash.
        output_dir: New directory receiving model, nodes, profiles and serving.json.
        profiles: Names from search.profiles.game_profiles to package. An empty
            tuple includes every training profile. Runtime rejects unlisted rules.
        index_filename: Index file within each profile, usually index.npz. Select
            random_index.npz for a model trained with the random-reference control.
            Preparation checks gathered features against the actual training sidecar.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    run_dir: Path
    dataset_dir: Path
    nodes: Path
    output_dir: Path
    profiles: tuple[str, ...] = ()
    index_filename: str = "index.npz"


def prepare(settings: PreparationSettings) -> Path:
    """Verify input provenance and write a portable word-prediction directory.

    The saved dataset and sidecar hashes must match the trained run. For each
    profile, up to 1,024 evenly spaced training pairs must reproduce its recorded
    graph measurements. This catches different reference words even when column
    names and array sizes match. The manifest is written after all files succeed.
    An existing output directory is rejected. Failure can leave partial files,
    which contain no serving.json and must be removed before retrying.

    Returns:
        Path to serving.json, accepted by SavedWordPredictor.load or SEARCH_MODEL_PATH.
    """
    # Match the word mapping and training sidecars to the run before copying files.
    identity = ExperimentIdentity.model_validate_json(
        (settings.run_dir / "identity.json").read_text()
    )
    inputs = json.loads((settings.dataset_dir / "inputs.json").read_text())
    if sha256_file(settings.nodes) != inputs["nodes_sha256"]:
        raise ValueError(
            "The node file differs from the training graph's word mapping."
        )
    if identity.data.graph_revision != inputs["edges_sha256"]:
        raise ValueError("The run and dataset identify different graph snapshots.")
    if identity.data.structural_path is None or identity.structural_sha256 is None:
        raise ValueError("Graph-model preparation requires the run's graph sidecar.")
    structure_path = settings.dataset_dir / identity.data.structural_path.name
    examples_path = settings.dataset_dir / "examples.pt"
    if (
        sha256_file(structure_path) != identity.structural_sha256
        or sha256_file(examples_path) != identity.examples_sha256
    ):
        raise ValueError(
            "The training sidecar or word-pair metadata differs from the run."
        )
    structure = torch.load(
        structure_path, map_location="cpu", mmap=True, weights_only=True
    )
    examples = torch.load(examples_path, map_location="cpu", weights_only=True)
    if (
        structure["dataset_sha256"] != identity.dataset_sha256
        or examples["dataset_sha256"] != identity.dataset_sha256
        or tuple(structure["schema"]) != identity.structural_schema
    ):
        raise ValueError(
            "The input files do not describe the trained dataset's rows and columns."
        )
    model = load_model(
        settings.run_dir / "candidate_model.pt",
        torch.device("cpu"),
        expected_graph_columns=identity.structural_schema,
    )
    count = landmarks_from_width(model.settings.features.graph_feature_count)
    rules = game_profiles()
    selected = settings.profiles or tuple(examples["profiles"])
    if len(set(selected)) != len(selected) or any(
        name not in rules or name not in examples["profiles"] for name in selected
    ):
        raise ValueError(
            "Select distinct profiles present in both the dataset and game profile definitions."
        )

    # Export current semantic metadata without changing the model's trained tensors.
    settings.output_dir.mkdir(parents=True, exist_ok=False)
    export_model(
        model,
        settings.output_dir / "model.pt",
        graph_columns=identity.structural_schema,
    )
    shutil.copyfile(settings.nodes, settings.output_dir / "nodes.parquet")
    profiles = []
    for name in selected:
        index = GraphFeatureIndex.load(
            settings.dataset_dir / name / settings.index_filename
        )
        names = index.schema(count or None)
        if model.settings.features.graph_feature_count == LOCAL_PAIR_WIDTH:
            names = names[:LOCAL_PAIR_WIDTH]
        if tuple(names) != identity.structural_schema:
            raise ValueError(f"Graph columns differ from the trained model for {name}.")

        # Compare actual gathered values with rows used in training. The input hash
        # alone cannot establish that an arbitrary reference table produced them.
        profile_id = examples["profiles"].index(name)
        rows = (examples["profile_ids"] == profile_id).nonzero().flatten()
        if not len(rows):
            raise ValueError(f"The training metadata contains no rows for {name}.")
        rows = rows[np.linspace(0, len(rows) - 1, min(1024, len(rows)), dtype=int)]
        actual = index.pairs(examples["node_pairs"][rows].numpy(), count or None)[
            :, : len(names)
        ]
        expected = structure["features"][rows].numpy()
        if not np.allclose(actual, expected, rtol=0, atol=1e-6):
            raise ValueError(
                f"The reference tables do not reproduce the training inputs for {name}."
            )
        target = settings.output_dir / f"{name}.npz"
        index.save(target)
        profiles.append(
            GraphProfile(
                constraints=rules[name],
                index=SavedFile(path=Path(target.name), sha256=sha256_file(target)),
            )
        )
        del index

    # Content hashes fix the packaged files. Relative paths allow moving the whole
    # directory to another machine without changing the serving configuration.
    manifest = ServingManifest(
        model=SavedFile(
            path=Path("model.pt"), sha256=sha256_file(settings.output_dir / "model.pt")
        ),
        inputs=InputSchema(graph_columns=identity.structural_schema),
        nodes=SavedFile(
            path=Path("nodes.parquet"),
            sha256=sha256_file(settings.output_dir / "nodes.parquet"),
        ),
        profiles=tuple(profiles),
    )
    path = settings.output_dir / "serving.json"
    path.write_text(manifest.model_dump_json(indent=2))
    return path


if __name__ == "__main__":
    prepare(CliApp.run(PreparationSettings))
