#!/usr/bin/env bash
# Generate profile-specific training data on the previously provisioned GPU host.
set -euo pipefail

# Keep the frozen preparation source separate from later model experiments.
run_root=${1:?Supply the absolute experiment directory.}
python=${2:?Supply the absolute Python executable from the provisioned environment.}
mkdir -p "$run_root/data"
exec >> "$run_root/preparation.log" 2>&1
trap 'result=$?; printf "%s\n" "$result" > "$run_root/preparation-exit-status"; exit "$result"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTHONPATH="$run_root/preparation-source/apps"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export POLARS_MAX_THREADS=4
export MPLCONFIGDIR="$run_root/matplotlib"
export PYTHONUNBUFFERED=1

# A transferred NumPy file becomes visible under its final name only after rsync finishes.
while [[ ! -f "$run_root/resources/vertex_embeddings.npy" ]]; do sleep 10; done
"$python" -m search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples \
    --graph-dir "$run_root/resources/graph" \
    --embeddings "$run_root/resources/vertex_embeddings.npy" \
    --output-dir "$run_root/data" \
    --goals 1024 --rows-per-goal 64 --landmarks 32 --seed 2027
