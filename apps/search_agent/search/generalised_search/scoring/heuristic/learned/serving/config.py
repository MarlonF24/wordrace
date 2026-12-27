"""Describe the model and saved lookup tables required for word-level prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from search_agent.search.contracts import SearchPolicies
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    GraphFeatureSettings,
)


class SavedFile(BaseModel):
    """Locate a file and verify that it has the contents selected for serving."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    path: Path
    """Absolute path, or path relative to the containing manifest file."""
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    """SHA-256 digest of the complete file, written during preparation."""

    def resolve(self, manifest_dir: Path) -> Path:
        """Resolve the path and reject contents that differ from the manifest."""
        path = self.path if self.path.is_absolute() else manifest_dir / self.path
        if sha256_file(path) != self.sha256:
            raise ValueError(f"Serving file contents differ from the manifest: {path}")
        return path


class ServingManifest(BaseModel):
    """Record one model and the rule-independent assets that supply its inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    format_version: Literal[3] = 3
    """Version of the general-serving manifest schema."""
    model: SavedFile
    """Neural bundle, including the semantic names of its input columns."""
    nodes: SavedFile
    """Vertex-ID/word Parquet shared by all feature tables."""
    tables: tuple[SavedFile, ...]
    """Checksummed raw/lemma background and tagged adjacency files."""
    features: GraphFeatureSettings | None
    """Reference count and use of exact rule-filtered local measurements.
    None describes the rule-only baseline and requires no graph inputs."""
    search: SearchPolicies = Field(default_factory=SearchPolicies)
    """Selected regular/Collide ordering for this one fitted model."""
