"""Typed runtime configuration for the search service."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class SearchServiceSettings(BaseSettings):
    """Read the search service's connection and runtime choices from the environment.

    The .env file is read relative to the process working directory. Unknown settings
    are ignored. This object loads configuration; it does not open a database session.
    """

    db_host: str = "localhost"
    """Hostname of the PostgreSQL server holding dictionary and embeddings."""
    db_port: int = 5432
    """PostgreSQL TCP port."""
    db_name: str = "wordrace"
    """Database name on that server."""
    db_user: str = "postgres"
    """Database account used by search and data-generation queries."""
    db_password: str = "12345678"
    """Password for that account; deployments supply it through the
    environment rather than using the development default."""
    api_host: str = "127.0.0.1"
    """Interface on which the HTTP process listens. 127.0.0.1 accepts
    local connections; deployment configuration can select another interface."""
    metrics_port: int | None = Field(default=None, ge=1, le=65535)
    """Optional Prometheus listener on API_HOST. Compose keeps this port internal."""
    api_port: int = 8000
    """HTTP port used when main.serve starts the service."""
    search_algorithm: Literal["uniform_cost", "igraph", "learned"] = "uniform_cost"
    """Choose how the API looks for routes. The default, uniform_cost, uses
    the saved graph. It works backwards from the target in regular games and
    follows clicks from both ends in Collide. The igraph option needs a raw
    graph export. Learned search needs a model and access to PostgreSQL."""
    search_graph_dir: Path = Path(__file__).parent / "search" / "graph" / "compact"
    """Directory containing nodes.parquet and tagged/ adjacency
    arrays. These files describe one dictionary snapshot for all rule masks."""
    search_max_expansions: int = Field(default=500, ge=1)
    """Maximum number of words whose neighbours may be
    read per array-backed request, shared between both search lanes."""
    search_timeout_seconds: float = Field(default=2, gt=0)
    """Cooperative traversal timeout in seconds. A route
    found before a resource limit is returned even if optimality is unproved."""
    verification_max_expansions: int = Field(default=50_000, ge=1)
    """Work budget for background record verification, independent of live hints."""
    verification_timeout_seconds: float = Field(default=30, gt=0)
    """Traversal timeout for background record verification."""
    search_model_path: Path = (
        Path(__file__).parent
        / "search"
        / "generalised_search"
        / "scoring"
        / "heuristic"
        / "learned"
        / "artifacts"
        / "models"
        / "serving"
        / "serving.json"
    )
    """Path to the JSON file that selects a trained model, its input files
    and how each game mode uses its predictions. Used for learned search."""
    max_filtered_graph_cache_size: int = Field(default=4, ge=1)
    """How many recent rule combinations each igraph search or benchmark
    keeps in memory. A higher limit saves repeated filtering but uses more RAM.
    The two complete graphs used by IgraphSearch do not count toward this limit."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    def database_url(self, driver: str = "asyncpg") -> str:
        """Construct a database URL containing the configured account credentials.

        Args:
            driver: SQLAlchemy PostgreSQL driver suffix, such as asyncpg or psycopg2.
                An empty string produces postgresql:// without a driver suffix.

        Returns:
            Connection URL with the password included, for database clients. Avoid
            logging the returned string; it is not a redacted description of the connection.
        """
        return URL.create(
            drivername=f"postgresql+{driver}" if driver else "postgresql",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        ).render_as_string(hide_password=False)


ENV = SearchServiceSettings()
"""Search-service settings loaded from the process environment and local .env file."""

# Validate public inputs once. Lookup and scorer objects keep their existing Python interfaces.
CALL_VALIDATION = ConfigDict(arbitrary_types_allowed=True, strict=True)
"""Pydantic call-validation options for project objects and public search inputs."""
