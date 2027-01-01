#!/usr/bin/env bash

# Run from any directory to migrate the configured database and start the local stack.
# Requires a repository .env, Bun, uv and a reachable PostgreSQL server. The search
# service also needs its prepared graph; use the web README for a web-only sample.
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
web_directory="$repository_root/apps/nextjs_app"
search_directory="$repository_root/apps"

# Start the web/search servers and background game history worker with the repository's database settings.
# Stop before running migrations if the local configuration is missing.
if [[ ! -f "$repository_root/.env" ]]; then
    printf 'Create %s from .env.example and set the host database connection first.\n' "$repository_root/.env" >&2
    exit 1
fi

# The search service's embeddings table references dictionary.words, which
# the web app creates. Finish both migrations before starting either server.
(cd "$web_directory" && bun --env-file=../../.env run db:migrate)
uv run --directory "$search_directory" --project search_agent --env-file ../.env \
    alembic -c search_agent/alembic.ini upgrade head

# Keep all development process logs in this terminal. If a process exits or the
# developer presses Ctrl+C, stop the remaining processes before returning.
process_ids=()
# Ask every recorded child process to stop, then reap it before the launcher exits.
stop_servers() {
    if ((${#process_ids[@]})); then
        kill "${process_ids[@]}" 2>/dev/null || true
        wait "${process_ids[@]}" 2>/dev/null || true
    fi
}
trap stop_servers EXIT INT TERM

# Each app resolves its own files relative to its working directory.
# Save each process ID immediately so the exit handler can stop it.
(cd "$web_directory" && bun --env-file=../../.env run dev) &
process_ids+=("$!")
(cd "$search_directory" && uv run --project search_agent --env-file ../.env \
    python -m search_agent.main serve) &
process_ids+=("$!")

# Let the worker check saved routes and remove deleted games while the servers handle requests.
(cd "$web_directory" && bun --env-file=../../.env run history:process) &
process_ids+=("$!")

wait -n "${process_ids[@]}"
