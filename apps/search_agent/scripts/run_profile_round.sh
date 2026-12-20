#!/usr/bin/env bash
# Install the frozen training environment and execute all stages after preparation.
set -euo pipefail

# Store process state and all outputs outside the frozen source directory.
run_root=${1:?Supply the absolute experiment directory.}
base_python=${2:?Supply the provisioned Python executable.}
exec >> "$run_root/round.log" 2>&1
trap 'result=$?; printf "%s\n" "$result" > "$run_root/exit-status"; exit "$result"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
local_root=$(dirname "$run_root")
export UV_CACHE_DIR="$local_root/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$local_root/.local/share/uv/python"
export PYTHONPATH="$run_root/source/apps"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export POLARS_MAX_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$run_root/matplotlib"
export PYTHONUNBUFFERED=1

# Keep the exact submitted source, including files not yet committed to Git.
if [[ ! -f "$run_root/source.tar.gz" ]]; then
    tar --exclude='.venv' --exclude='__pycache__' -czf "$run_root/source.tar.gz" -C "$run_root/source" .
fi
if [[ ! -f "$run_root/preparation-source.tar.gz" ]]; then
    tar --exclude='.venv' --exclude='__pycache__' -czf "$run_root/preparation-source.tar.gz" -C "$run_root/preparation-source" .
fi
sha256sum "$run_root/source.tar.gz" "$run_root/preparation-source.tar.gz" > "$run_root/source-sha256.txt"
uv sync --frozen --python "$base_python" --project "$run_root/source/apps/search_agent"
python="$run_root/source/apps/search_agent/.venv/bin/python"
"$python" - <<'PY' > "$run_root/runtime.json"
import importlib.metadata
import json
import platform
import torch

# Verify the intended accelerator before starting the model queue.
assert torch.cuda.is_available(), "CUDA is unavailable"
print(json.dumps({
    "python": platform.python_version(),
    "gpu": torch.cuda.get_device_name(0),
    "cuda": torch.version.cuda,
    "packages": {name: importlib.metadata.version(name) for name in (
        "torch", "lightning", "torchmetrics", "numpy", "igraph", "polars", "scikit-learn", "pydantic"
    )},
}, indent=2))
PY

# A preparation failure is reported directly rather than leaving training waiting forever.
while [[ ! -f "$run_root/preparation-exit-status" ]]; do sleep 10; done
if [[ $(cat "$run_root/preparation-exit-status") != 0 ]]; then
    printf 'Dataset preparation failed; inspect preparation.log.\n'
    exit 1
fi
"$python" -m search_agent.search.deep_learn.experiments.round --root "$run_root"
