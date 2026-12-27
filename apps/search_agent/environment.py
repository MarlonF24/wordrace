"""Typed runtime configuration for the search service."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    """Read the search service's connection and runtime choices from the environment.

    Attributes:
        db_host: Hostname of the PostgreSQL server holding dictionary and embeddings.
        db_port: PostgreSQL TCP port.
        db_name: Database name on that server.
        db_user: Database account used by search and data-generation queries.
        db_password: Password for that account; deployments supply it through the
            environment rather than using the development default.
        api_host: Interface on which the HTTP process listens. 127.0.0.1 accepts
            local connections; deployment configuration can select another interface.
        api_port: HTTP port used when main.serve starts the service.
        search_algorithm: "uniform_cost" traverses saved graph arrays in both
            directions for regular games and follows outgoing links from both
            players in Collide. "igraph" and "learned" require their own artifacts.
        search_graph_dir: Directory containing nodes.parquet and tagged/ adjacency
            arrays. These files describe one dictionary snapshot for all rule masks.
        search_max_expansions: Maximum number of words whose neighbours may be
            read per array-backed request, shared between both search lanes.
        search_timeout_seconds: Cooperative traversal timeout in seconds. A route
            found before a resource limit is returned even if optimality is unproved.
        search_model_path: Weight file or JSON serving manifest selected by learned
            search. A manifest also supplies the model's graph lookup tables.
        max_filtered_graph_cache_size: Maximum number of rule-filtered graph copies
            retained across IgraphSearch instances. Base raw/lemma graphs are separate.
            Increasing this saves rebuilds but consumes more memory.

    The .env file is read relative to the process working directory. Unknown settings
    are ignored. This object loads configuration; it does not open a database session.
    """

    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "wordrace"
    db_user: str = "postgres"
    db_password: str = "12345678"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    search_algorithm: Literal["uniform_cost", "igraph", "learned"] = "uniform_cost"
    search_graph_dir: Path = Path(__file__).parent / "search" / "graph" / "compact"
    search_max_expansions: int = Field(default=500, ge=1)
    search_timeout_seconds: float = Field(default=2, gt=0)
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
    max_filtered_graph_cache_size: int = Field(
        default=4, ge=1
    )  # Maximum number of filtered graphs to cache in memory for igraph searches.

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


ENV = Settings()

# Validate public inputs once. Lookup and scorer objects keep their existing Python interfaces.
CALL_VALIDATION = ConfigDict(arbitrary_types_allowed=True, strict=True)
