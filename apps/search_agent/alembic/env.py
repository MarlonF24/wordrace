"""Apply search migrations or print their SQL for inspection.

The search tables live in the search schema. Revision history stays in
ml.alembic_version so existing installations resume at the correct migration.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config
from sqlalchemy.schema import CreateSchema

from alembic import context

from search_agent.db.search import SEARCH_SCHEMA_NAME, SearchBase
from search_agent.environment import ENV

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

MIGRATION_LEDGER_SCHEMA = "ml"
target_metadata = SearchBase.metadata


def include_name(name, type_, parent_names):
    """Limit autogeneration to the tables this service manages.

    Args:
        name: Database object under inspection.
        type_: Alembic's object kind, such as schema or table.
        parent_names: Names of the enclosing objects, including the full table name.

    Returns:
        Whether Alembic should compare this object with the model definitions.
        Web migrations manage the dictionary and player tables separately.
    """
    if type_ == "schema":
        return name == SEARCH_SCHEMA_NAME
    if type_ == "table":
        return parent_names.get("schema_qualified_table_name") in target_metadata.tables
    return True


def run_migrations_offline() -> None:
    """Write SQL for the configured database dialect without connecting to PostgreSQL."""
    url = config.get_main_option("sqlalchemy.url", ENV.database_url())
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=True,
        include_name=include_name,
        version_table_schema=MIGRATION_LEDGER_SCHEMA,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Apply the requested revisions using Alembic's open PostgreSQL connection.

    Args:
        connection: Connection with permission to create the revision schema
            on first use and to apply the selected changes.
    """
    # Alembic needs its schema before it can create the schema-qualified version table.
    with connection.begin():
        connection.execute(CreateSchema(MIGRATION_LEDGER_SCHEMA, if_not_exists=True))

    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_schemas=True,
        include_name=include_name,
        version_table_schema=MIGRATION_LEDGER_SCHEMA,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Open one migration connection and release it even when a revision fails."""
    section = config.get_section(config.config_ini_section, {})
    if not section.get("sqlalchemy.url"):
        section["sqlalchemy.url"] = ENV.database_url()

    connectable = async_engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    # Alembic's migration callbacks run synchronously on this connection.
    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_async_migrations())
