#!/bin/bash
# Slurm job: several seeds and strengths of ribbon_box or slot for one fit, side by side on one GPU.
#
# From the root of the clone, with the seeds and the strengths as quoted lists:
#     sbatch --account=ACCOUNT --time=TIME simulations/jobs/seeds.sh ribbon_box "0 1 2 3 4" "1" \
#         --out OUT/ribbon/n3 --model FITS/phosphorus-n3/best.pt --start OUT/ribbon/n3/start.npz
#     sbatch --account=ACCOUNT --time=TIME simulations/jobs/seeds.sh slot "0 1 2" "0.6 1 1.3" \
#         --out OUT/slot/n2 --model FITS/phosphorus-n2/best.pt
# At most PARALLEL runs (default: one per CPU core) at a time. The first run relaxes the start file
# of the fit, the others wait for it. The same command resumes unfinished runs and skips finished
# ones (summary.json in OUT/M*_x<strength>_seed<seed>; strengths written as the scripts write them,
# 1 not 1.0). Logs: --out/logs/. The job exits non-zero if a run failed.
#
#SBATCH --job-name=dualectic-seeds
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=dualectic-seeds-%j.out

set -uo pipefail
USAGE='usage: seeds.sh ribbon_box|slot "SEEDS" "STRENGTHS" --out DIR --model FILE [ARGS...]'
export SCRIPT=${1:?$USAGE}
SEEDS=${2:?$USAGE} STRENGTHS=${3:?$USAGE}
shift 3
OUT=
for ((i = 1; i < $#; i++)); do
    [[ ${!i} == --out ]] && j=$((i + 1)) && OUT=${!j}
done
export OUT=${OUT:?$USAGE}
REPO=${DUALECTIC_REPO:-$PWD}
VENV=${DUALECTIC_VENV:-$HOME/venv-dualectic}
PARALLEL=${PARALLEL:-${SLURM_CPUS_PER_TASK:-5}}
[[ -f $REPO/simulations/$SCRIPT.py ]] || { echo "$0: no $SCRIPT in $REPO" >&2; exit 2; }

set +u
module load StdEnv/2023 python/3.11
CUDA=${DUALECTIC_CUDA:-cuda/$("$VENV/bin/python" -c 'import torch; print(torch.version.cuda)')}
module load "$CUDA"
source "$VENV/bin/activate" || exit 2
set -u
export OMP_NUM_THREADS=1
export PYTHONPATH="$REPO/src:$REPO"
cd "$REPO" || exit 2
mkdir -p "$OUT/logs" && rm -f "$OUT/logs/failed" || exit 2
git log -1 --format='commit %H %ad %s'
if command -v nvidia-cuda-mps-control > /dev/null; then  # lets the processes share the GPU
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d
    trap 'echo quit | nvidia-cuda-mps-control' EXIT
fi

started() {  # a start file, not the temporary one being written
    local f
    for f in "$OUT"/start*.npz; do [[ -f $f && $(basename "$f") != *tmp* ]] && return 0; done
    return 1
}
one() {  # INDEX STRENGTH SEED ARGS...
    local index=$1 name="x$2_seed$3" strength=$2 seed=$3 waited=0 status
    shift 3
    if compgen -G "$OUT/M*_x${strength}_seed${seed}/summary.json" > /dev/null; then
        echo "$name: finished before"
        return 0
    fi
    while ((index > 0 && waited < 600)) && ! started && [[ ! -f $OUT/logs/failed ]]; do
        sleep 2
        waited=$((waited + 2)); done
    python -u -W ignore -m "simulations.$SCRIPT" "$@" --strength "$strength" --seed "$seed" \
        > "$OUT/logs/$name.log" 2>&1
    status=$?
    ((status)) && touch "$OUT/logs/failed"
    echo "$name: exit $status, $(tail -n 1 "$OUT/logs/$name.log")"
    return $status
}
export -f started one

index=0
for strength in $STRENGTHS; do
    for seed in $SEEDS; do
        echo "$index $strength $seed"
        index=$((index + 1))
    done
done | xargs -P "$PARALLEL" -L 1 bash -c 'n=$#; set -- "${@:n-2:3}" "${@:1:n-3}"; one "$@"' _ "$@"
