#!/usr/bin/env bash
# Run from the repository root after applying the web migrations. Generate both
# Python modules from the same database before regenerating the TypeScript client.
set -euo pipefail

# Load the trusted development settings before changing into the search project.
source .env
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Let the PostgreSQL driver handle credentials directly. Characters such as
# @ and / in a password would have a different meaning inside a connection URL.
export PGHOST="$DB_HOST" PGPORT="$DB_PORT" PGDATABASE="$DB_NAME"
export PGUSER="$DB_USER" PGPASSWORD="$DB_PASSWORD"

# The schema names are configurable. Python callers always import the same two modules.
mkdir -p db/generated
uv run sqlacodegen --generator declarative postgresql:// --schemas="$DATA_SCHEMA" --outfile=db/generated/public.py
uv run sqlacodegen --generator declarative postgresql:// --schemas="$DICT_SCHEMA" --outfile=db/generated/dictionary.py
