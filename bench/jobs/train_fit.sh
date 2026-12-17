#!/bin/bash
# Slurm job: one phosphorus fit (scripts/train/fit.py) on one GPU, continuing from the last
# checkpoint; resubmit after a time limit until the log says the run stopped.
#
# Once, on a login node: bash bench/jobs/setup_env.sh, then fetch the data there:
#     module load StdEnv/2023 python/3.11 && source ~/venv-dualectic/bin/activate
#     PYTHONPATH=src:. python -m scripts.train.fit phosphorus --fetch-only
# Then, from the root of the clone:
#     export DUALECTIC_OUT=/path/to/runs/phosphorus
#     sbatch --account=ACCOUNT bench/jobs/train_fit.sh phosphorus [options of fit.py]
# Same options at every resubmission. Results in $DUALECTIC_OUT: best.pt, checkpoint.pt,
# log.jsonl. DUALECTIC_WORKERS > 0 spreads every batch over that many processes on the GPU (one
# core and about 8G more per worker). The fit at n_max 4 needs 2.6 GB and one core.
#
#SBATCH --job-name=dualectic-train
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=dualectic-train-%j.out

set -euo pipefail
DATASET=${1:?usage: sbatch --account=ACCOUNT bench/jobs/train_fit.sh phosphorus [options]}
shift
REPO=${DUALECTIC_REPO:-$SLURM_SUBMIT_DIR}  # the clone; by default where the job was submitted
OUT=${DUALECTIC_OUT:?set DUALECTIC_OUT to a run directory outside the clone}
VENV=${DUALECTIC_VENV:-$HOME/venv-dualectic}  # made by bench/jobs/setup_env.sh
WORKERS=${DUALECTIC_WORKERS:-0}

set +u  # some module systems and activate scripts read unset variables
module load StdEnv/2023 python/3.11
CUDA=${DUALECTIC_CUDA:-cuda/$("$VENV/bin/python" -c 'import torch; print(torch.version.cuda)')}
module load "$CUDA"
source "$VENV/bin/activate"
set -u

export OMP_NUM_THREADS=1
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"  # the package of this clone
cd "$REPO"
git log -1 --format='commit %H %ad %s'
git status --short --untracked-files=no
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
[ "$GPUS" -gt 0 ] || { echo "$0: PyTorch sees no GPU with $CUDA loaded" >&2; exit 1; }
python -m scripts.train.fit "$DATASET" --out "$OUT" --resume --devices cuda:0 \
    --workers "$WORKERS" --threads 1 "$@"
