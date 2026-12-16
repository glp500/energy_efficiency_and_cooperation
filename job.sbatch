#!/bin/bash
# =============================================================================
# Slurm GPU Batch Job: Single-GPU Measured Episode Block
# =============================================================================
# Runs one frozen allocation task on a single NVIDIA RTX A6000 (48 GB) node,
# wrapped by experiment/measure.py for 1 Hz NVML GPU energy accounting.
#
# Usage:
#   sbatch --time=<wall_minutes> job.sbatch <allocation_dir> <task_index>
#
#SBATCH --partition=defq
#SBATCH --constraint=A6000
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

root="${1:?Provide a frozen allocation directory}"
index="${2:-0}"

# -----------------------------------------------------------------------------
# 1. Runtime Environment & Local Caches
# -----------------------------------------------------------------------------
export CONDA_PREFIX="${CONDA_PREFIX:-$PWD/.conda/runtime}"
export PATH="$CONDA_PREFIX/bin:$PATH"

export COORDINATION_RUN_ROOT="$root"
export HF_HOME="$PWD/.cache/huggingface"
export XDG_CACHE_HOME="$PWD/.cache/xdg"
export VLLM_CACHE_ROOT="$PWD/.cache/vllm"
export TRITON_CACHE_DIR="$PWD/.cache/triton"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# -----------------------------------------------------------------------------
# 2. Verify Exact Allocated Wall Time & Run Preflight Check
# -----------------------------------------------------------------------------
export COORDINATION_ALLOCATED_SECONDS="$(squeue -h -j "$SLURM_JOB_ID" -o '%l' | "$CONDA_PREFIX/bin/python" -c '
import sys
value = sys.stdin.read().strip()
days, value = value.split("-", 1) if "-" in value else ("0", value)
print(int(days) * 86400 + sum(int(v) * 60**i for i, v in enumerate(reversed(value.split(":")))))
')"
test -n "$COORDINATION_ALLOCATED_SECONDS"

set +e
begin="$("$CONDA_PREFIX/bin/python" experiment/run.py preflight "$root" --index "$index")"
status=$?
set -e

if [ "$status" -eq 3 ]; then
    # Off-peak window check deferred this task before any files were written.
    sbatch --begin="$begin" --time="$((COORDINATION_ALLOCATED_SECONDS / 60))" \
        --job-name="$SLURM_JOB_NAME" --dependency=singleton \
        ${COORDINATION_NODELIST:+--nodelist="$COORDINATION_NODELIST" --export=ALL,COORDINATION_NODELIST="$COORDINATION_NODELIST"} \
        job.sbatch "$root" "$index"
    exit 0
fi
test "$status" -eq 0

# -----------------------------------------------------------------------------
# 3. Execute Measured Episode Block (NVML + CodeCarbon + EcoLogits)
# -----------------------------------------------------------------------------
# Send SIGTERM 45 s before Slurm wall time so energy logs and manifests flush cleanly.
limit=$((COORDINATION_ALLOCATED_SECONDS - 45))
test "$limit" -gt 0

"$CONDA_PREFIX/bin/python" experiment/measure.py "$root/energy/$(printf '%04d' "$index")" -- \
    timeout --signal=TERM --kill-after=20s "${limit}s" \
    "$CONDA_PREFIX/bin/python" experiment/run.py batch "$root" --index "$index"
