#!/usr/bin/env bash
# Collect model artifacts and reports after a detached remote round terminates.
set -euo pipefail

# Restrict the remote path to shell-safe absolute paths used by this experiment layout.
remote_root=${1:?Supply the absolute remote experiment directory.}
destination=${2:?Supply the local results directory.}
host=${3:-dm021e.student.liacs.nl}
if [[ "$remote_root" != /* || "$remote_root" =~ [^a-zA-Z0-9_./-] ]]; then
    printf 'Remote directory must be an absolute path using letters, digits, _, -, . and /.\n' >&2
    exit 2
fi
mkdir -p "$destination"
exec >> "$destination/collection.log" 2>&1
trap 'result=$?; printf "%s\n" "$result" > "$destination/collection-exit-status"; exit "$result"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Network interruptions are retried while the remote job remains independently detached.
deadline=$(( $(date +%s) + 86400 ))
while true; do
    if result=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$host" "cat $remote_root/exit-status"); then
        break
    fi
    if (( $(date +%s) >= deadline )); then
        printf 'Collection timed out; inspect the detached remote job.\n'
        exit 1
    fi
    sleep 30
done

# Keep datasets/indexes and trial checkpoints on the server; collect the selected full checkpoint.
rsync -az --partial --protect-args \
    --exclude='/data/***' --exclude='/resources/***' \
    --exclude='/source/***' --exclude='/preparation-source/***' \
    --exclude='/parent-ordering-data/***' --exclude='/parent-ordering-source/***' \
    --exclude='/matplotlib/***' --exclude='**/checkpoints/***' \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=20' "$host:$remote_root/" "$destination/"

# Retain input hashes, generation settings and exact landmark IDs without copying arrays.
rsync -az --partial --protect-args \
    --include='*/' --include='inputs.json' --include='ready.json' \
    --include='embedding_audit.json' --include='complete.json' \
    --include='cached-index-provenance.json' --include='goals.npy' --exclude='*' \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=20' "$host:$remote_root/data/" "$destination/data-manifest/"
if [[ "$result" != 0 ]]; then
    printf 'Remote round failed with status %s; diagnostics were collected.\n' "$result"
    exit 1
fi
test -f "$destination/complete.json"
test -f "$destination/final-results/REPORT.md"
date -u > "$destination/collected-at.txt"
