"""Describe the model and saved lookup tables required for word-level prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.artifacts import sha256_file
from search_agent.search.deep_learn.features.schema import InputSchema


class SavedFile(BaseModel):
    """Locate a file and verify that it has the contents selected for serving.

    Attributes:
        path: Absolute path, or path relative to the containing manifest file.
        sha256: SHA-256 digest of the complete file, written during preparation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def resolve(self, manifest_dir: Path) -> Path:
        """Resolve the path and reject contents that differ from the manifest."""
        path = self.path if self.path.is_absolute() else manifest_dir / self.path
        if sha256_file(path) != self.sha256:
            raise ValueError(f"Serving file contents differ from the manifest: {path}")
        return path


class GraphProfile(BaseModel):
    """Associate saved graph measurements with the exact rules used to compute them.

    Attributes:
        constraints: Legal links described by this graph. All fields must match
            the requested rules before these measurements can be used.
        index: GraphFeatureIndex arrays, including the ordered reference-word IDs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    constraints: EdgeConstraints
    index: SavedFile


class ServingManifest(BaseModel):
    """Describe all files and column meanings needed to serve a neural model.

    Attributes:
        format_version: Version of this manifest's field definitions.
        model: Exported neural bundle containing architecture settings and weights.
        inputs: Meaning and order of all feature groups before model selection.
        nodes: Parquet table containing unique word and contiguous node_id columns.
            IDs must be the same ones used to create every listed graph index.
        profiles: Saved measurements for each supported combination of game rules.
            Unknown combinations raise an error instead of using another graph.

    Prediction retains at most one graph profile for reuse. Concurrent searches can
    temporarily hold other profiles until their bound predictors are released.
    The graph itself and the complete embedding table are never loaded here.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    format_version: int = Field(default=1, ge=1, le=1)
    model: SavedFile
    inputs: InputSchema
    nodes: SavedFile | None = None
    profiles: tuple[GraphProfile, ...] = ()

    @model_validator(mode="after")
    def require_complete_graph_files(self) -> Self:
        """Require graph files together and reject duplicate rule combinations."""
        # A graph model needs both the word-to-ID mapping and rule-specific arrays.
        if bool(self.inputs.graph_columns) != (
            self.nodes is not None and bool(self.profiles)
        ):
            raise ValueError(
                "Graph inputs require both nodes and at least one profile."
            )
        if not self.inputs.graph_columns and (self.nodes is not None or self.profiles):
            raise ValueError(
                "A model without graph inputs must omit graph lookup files."
            )

        # Duplicate definitions would make profile selection depend on list order.
        constraints = [profile.constraints for profile in self.profiles]
        if len(set(constraints)) != len(constraints):
            raise ValueError("Each serving profile must use distinct game rules.")
        return self
