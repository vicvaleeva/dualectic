#!/bin/bash
# Slurm job of Section sec:results on one GPU: water, then the nanotube bundle, supercells
# m = 1, 2, 4, 8, 16, l_max 4 to 8, each against pseudo-MBD of the same supercell
# (python -m bench.scaling).
#
# Once, on a login node: bash bench/jobs/setup_env.sh. Then, from the root of the clone:
#     sbatch --account=ACCOUNT bench/jobs/results_scaling.sh             # both systems
#     sbatch --account=ACCOUNT bench/jobs/results_scaling.sh nanotube    # one system only
# DUALECTIC_SCALING_OPTIONS adds options of bench.scaling (for example "--budget-reference 9000").
# DUALECTIC_CUDA (for example cuda/12.6) overrides the CUDA module. The job fetches nothing from
# the network: the water cell is read from bench/data/water64.txt, the nanotube cell is built.
#
# Writes bench/results/scaling_water_cuda.json and scaling_nanotube_cuda.json after every point;
# a resubmission continues where a job stopped. Reference arrays are cached in
# $DUALECTIC_BENCH_CACHE/scaling (default ~/.cache/dualectic/bench/scaling).
#
#SBATCH --job-name=dualectic-scaling
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=dualectic-scaling-%j.out

set -euo pipefail
PART=${1:-all}
REPO=${DUALECTIC_REPO:-$SLURM_SUBMIT_DIR}  # the clone; by default where the job was submitted
VENV=${DUALECTIC_VENV:-$HOME/venv-dualectic}  # made by bench/jobs/setup_env.sh

set +u  # some module systems and activate scripts read unset variables
module load StdEnv/2023 python/3.11
# PyTorch finds the GPU only with a CUDA module loaded: by default the version it was built for.
CUDA=${DUALECTIC_CUDA:-cuda/$("$VENV/bin/python" -c 'import torch; print(torch.version.cuda)')}
module load "$CUDA"
source "$VENV/bin/activate"
set -u

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"  # the package of this clone, not another
cd "$REPO"
git log -1 --format='commit %H %ad %s'
git status --short --untracked-files=no
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' || {
    echo "$0: PyTorch sees no GPU with $CUDA loaded; the job would run on the CPU" >&2
    exit 1
}
python -c 'import warp' 2>/dev/null || echo "no warp: fused=auto takes the PyTorch kernels"
for SYSTEM in water nanotube; do
    if [ "$PART" = all ] || [ "$PART" = "$SYSTEM" ]; then
        python -m bench.scaling "bench/results/scaling_${SYSTEM}_cuda.json" --system "$SYSTEM" \
            --device cuda ${DUALECTIC_SCALING_OPTIONS:-}
    fi
done
