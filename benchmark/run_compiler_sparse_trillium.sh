#!/usr/bin/env bash
#SBATCH --job-name=compiler-sparse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=compiler-sparse-%j.out

set -eo pipefail

module load StdEnv/2023
module load gcc/12.3 cuda/12.6 python/3.11.5

: "${SCRATCH:?SCRATCH must point to your Trillium scratch directory}"
repo="${SLURM_SUBMIT_DIR:-$PWD}"
venv="${BENCH_VENV:-$SCRATCH/venvs/gpu-backend}"
if [[ ! -f "$repo/benchmark/compiler_sparse_benchmark.py" ]]; then
    echo "Run from the gpu-backend repository root." >&2
    exit 1
fi
if [[ ! -x "$venv/bin/python" ]]; then
    echo "Python environment not found at $venv. Set BENCH_VENV to its path." >&2
    exit 1
fi

cd "$repo"
export NUMBA_CUDA_USE_NVIDIA_BINDING="${NUMBA_CUDA_USE_NVIDIA_BINDING:-1}"
export PYTHONUNBUFFERED=1

if [[ "${1:-}" == "--check-env" ]]; then
    "$venv/bin/python" -m pip check
    exec "$venv/bin/python" -m benchmark.compiler_sparse_benchmark --check-env
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Use sbatch for GPU runs (add --test for a synthetic check)." >&2
    echo "Use bash with --check-env to verify packages on a login node." >&2
    exit 1
fi

export BENCH_GIT_COMMIT
BENCH_GIT_COMMIT=$(git rev-parse HEAD)
output_dir="${BENCH_OUTPUT_ROOT:-$SCRATCH/compiler-sparse-results}/$SLURM_JOB_ID"
mkdir -p "$output_dir"
"$venv/bin/python" -m benchmark.compiler_sparse_benchmark "$@" \
    --output-dir "$output_dir" 2>&1 | tee "$output_dir/benchmark.log"
