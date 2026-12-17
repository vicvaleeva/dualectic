#!/bin/bash
# Slurm job for one simulation script on one GPU: any module of simulations/ with its arguments.
#
# Once, on a login node: bash bench/jobs/setup_env.sh. Then, from the root of the clone:
#     sbatch --account=ACCOUNT simulations/jobs/md.sh phosphorus nvt --out OUT/liquid \
#         --model FITS/phosphorus-n4/best.pt --molecules 496 --ps 30 --capture
# Every script resumes from its checkpoint: after a time limit, submit the same command again.
# Results go to --out, outside the clone. Directives can be overridden on the command line (for
# example --time=48:00:00).
#
#SBATCH --job-name=dualectic-sim
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=dualectic-sim-%j.out

set -euo pipefail
SCRIPT=${1:?usage: sbatch --account=ACCOUNT md.sh SCRIPT [ARGS...], SCRIPT e.g. phosphorus}
shift
REPO=${DUALECTIC_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
VENV=${DUALECTIC_VENV:-$HOME/venv-dualectic}

set +u
module load StdEnv/2023 python/3.11
CUDA=${DUALECTIC_CUDA:-cuda/$("$VENV/bin/python" -c 'import torch; print(torch.version.cuda)')}
module load "$CUDA"
source "$VENV/bin/activate"
set -u

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
git log -1 --format='commit %H %ad %s'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -c 'import ase, torch; print("ase", ase.__version__, "torch", torch.__version__)'
python -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' || {
    echo "$0: PyTorch sees no GPU with $CUDA loaded" >&2
    exit 1
}
python -m "simulations.$SCRIPT" "$@"
