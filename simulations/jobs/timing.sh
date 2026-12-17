#!/bin/bash
# Slurm job: short GPU timing of the three paper simulations with the trained fits, one process
# per run (simulations.timing md), so that a failure stops only its own run.
#
# From the root of the clone, FITS holding phosphorus-n2, -n3, -n4 and -sr, each with best.pt:
#     sbatch --account=ACCOUNT simulations/jobs/timing.sh FITS OUT
# Runs: ribbon_box (160 periods) and slot (1032 atoms) with n2, n3, n4; the liquid
# (15,872 atoms, --capture) with sr, n2, n3, n4, interleaved so that partial results cover all
# three. Each run gets at most TIMING_RUN_S seconds, and no run starts once TIMING_BUDGET seconds
# have passed since the job began; the rest are marked skipped. OUT/timing_summary.csv has one row
# per run; the job exits non-zero unless every run is ok. Logs: OUT/<system>/<label>.log.
# Nothing depends on inherited PYTHONPATH or Slurm variables: the clone is the working directory
# (or DUALECTIC_REPO), threads are fixed at 2.
#
#SBATCH --job-name=dualectic-timing
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=dualectic-timing-%j.out

set -uo pipefail
FITS=${1:?usage: sbatch --account=ACCOUNT timing.sh FITS OUT}
OUT=${2:?usage: sbatch --account=ACCOUNT timing.sh FITS OUT}
REPO=${DUALECTIC_REPO:-$PWD}
VENV=${DUALECTIC_VENV:-$HOME/venv-dualectic}
BUDGET=${TIMING_BUDGET:-1500}  # seconds, under --time; the summary needs well under a minute
RUN_S=${TIMING_RUN_S:-480}
DEVICE=${TIMING_DEVICE:-cuda}
read -r -a EXTRA <<< "${TIMING_EXTRA:-}"  # e.g. --small --steps 16 for a test of the plumbing
[[ -f $REPO/simulations/timing.py ]] || { echo "$0: $REPO is not the clone" >&2; exit 2; }

set +u
module load StdEnv/2023 python/3.11
CUDA=${DUALECTIC_CUDA:-cuda/$("$VENV/bin/python" -c 'import torch; print(torch.version.cuda)')}
module load "$CUDA"
source "$VENV/bin/activate" || exit 2
set -u

export OMP_NUM_THREADS=2
export PYTHONPATH="$REPO/src:$REPO"
cd "$REPO" || exit 2
mkdir -p "$OUT" || exit 2
{
    git log -1 --format='commit %H %ad %s'
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null
    python -c 'import ase, torch; print("ase", ase.__version__, "torch", torch.__version__)'
    echo "device $DEVICE, budget $BUDGET s, per run $RUN_S s, ${TIMING_EXTRA:-}"
} > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"
if [[ $DEVICE == cuda* ]] && ! python -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
    echo "$0: PyTorch sees no GPU with $CUDA loaded" >&2
    exit 1
fi

: > "$OUT/status.txt"
for run in ribbon_box:n2 slot:n2 liquid:sr liquid:n2 ribbon_box:n3 slot:n3 liquid:n3 \
    ribbon_box:n4 slot:n4 liquid:n4; do
    system=${run%%:*} label=${run##*:}
    left=$((BUDGET - SECONDS))
    if ((left < 60)); then
        echo "$system $label skipped 0" >> "$OUT/status.txt"
        continue
    fi
    mkdir -p "$OUT/$system"
    rm -rf "${OUT:?}/$system/$label"
    begin=$SECONDS
    timeout -k 20 $((left < RUN_S ? left : RUN_S)) python -u -W ignore -m simulations.timing md \
        "$system" --out "$OUT/$system/$label" --model "$FITS/phosphorus-$label/best.pt" \
        --label "$label" --device "$DEVICE" --threads 2 ${EXTRA[@]+"${EXTRA[@]}"} \
        > "$OUT/$system/$label.log" 2>&1
    status=$?
    ((status == 124)) && status=timeout
    echo "$system $label $status $((SECONDS - begin))" | tee -a "$OUT/status.txt"
done
python -m simulations.timing summary --out "$OUT"
