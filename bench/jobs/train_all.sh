#!/bin/bash
# Submit the phosphorus fits of the simulations in two phases, each a job of train_fit.sh.
# Phase 1: the short-range ACE alone from a random start (phosphorus-phase1). Phase 2, once
# phase 1 has ended without error: four fits from its best.pt, the short-range model (sr) and the
# rings at n_max 2, 3, 4 (l_max 5), in phosphorus-sr, -n2, -n3, -n4. Loss weights E, F, S (eV and
# Angstrom): 1, 100, 1 for three quarters of phase 1, then 1000, 100, 10 at a tenth of the
# learning rates, and in phase 2.
#
# From the clone, after the data are fetched (see train_fit.sh):
#     export DUALECTIC_ROOT=/path/to/runs
#     bash bench/jobs/train_all.sh --account=ACCOUNT [sbatch options] [-- fit.py options]
# Variables:
#     DUALECTIC_EPOCHS1 (200), DUALECTIC_EPOCHS2 (30): epochs of phase 1 and phase 2
#     DUALECTIC_ACE (16,8,3,4,8,5.0): channels,radial,l_max,order,rank,cutoff of the ACE
#     DUALECTIC_TIME1 (6:00:00), DUALECTIC_TIME2 (24:00:00): time limits of the jobs
#     DUALECTIC_FITS (sr n2 n3 n4): fits of phase 2
#     DUALECTIC_PHASE: 1 or 2 submits that phase alone (2 without waiting for phase 1)
#     DUALECTIC_DRY_RUN=1: print the sbatch lines instead of submitting
# A fit stopped by its time limit continues from its checkpoint when its phase is submitted
# again; a phase-2 job leaves the queue if its phase 1 fails.

set -euo pipefail
ROOT=${DUALECTIC_ROOT:?set DUALECTIC_ROOT to a directory outside the clone}
case "$ROOT" in /*) ;; *) ROOT="$PWD/$ROOT" ;; esac  # before the cd below
case "$ROOT" in *,*) echo "$0: a comma in DUALECTIC_ROOT breaks --export" >&2; exit 1 ;; esac
EPOCHS1=${DUALECTIC_EPOCHS1:-200}
EPOCHS2=${DUALECTIC_EPOCHS2:-30}
ACE=${DUALECTIC_ACE:-16,8,3,4,8,5.0}
TIME1=${DUALECTIC_TIME1:-6:00:00}
TIME2=${DUALECTIC_TIME2:-24:00:00}
PHASE=${DUALECTIC_PHASE:-both}
DRY=${DUALECTIC_DRY_RUN:-0}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
case "$PHASE" in 1 | 2 | both) ;; *) echo "$0: DUALECTIC_PHASE is 1 or 2" >&2; exit 1 ;; esac

SBATCH_OPTIONS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    SBATCH_OPTIONS+=("$1")
    shift
done
[ $# -gt 0 ] && shift  # the "--"
FIT_OPTIONS=("$@")
COMMON=(--solve-frames 0 --resolve-every 0)

# submit NAME TIME [sbatch options] -- [train_fit.sh arguments]: prints the job id
submit() {
    local name=$1 limit=$2 out="$ROOT/$1" extra=()
    shift 2
    while [ "$1" != "--" ]; do
        extra+=("$1")
        shift
    done
    shift
    local line=(sbatch --parsable --time="$limit" "${SBATCH_OPTIONS[@]+"${SBATCH_OPTIONS[@]}"}"
        "${extra[@]+"${extra[@]}"}" --job-name="dualectic-$name" --output="$out/slurm-%j.out"
        --export="ALL,DUALECTIC_OUT=$out" bench/jobs/train_fit.sh "$@" "${COMMON[@]}"
        "${FIT_OPTIONS[@]+"${FIT_OPTIONS[@]}"}")
    if [ "$DRY" != 0 ]; then
        printf '%q ' "${line[@]}" >&2
        echo >&2
        echo "JOBID-$name"
    else
        mkdir -p "$out"
        local id
        id=$("${line[@]}")
        echo "$name: job ${id%%;*}" >&2
        echo "${id%%;*}"
    fi
}

cd "$REPO"  # the job's SLURM_SUBMIT_DIR, the clone train_fit.sh runs
DATASET=phosphorus
WAIT=()
if [ "$PHASE" != 2 ]; then
    FIRST=$(submit "$DATASET-phase1" "$TIME1" -- "$DATASET" --n-max 0 --ace "$ACE" \
        --epochs "$EPOCHS1" --lr 1e-2 --lr-readout 1e-2 --weights 1 100 1 \
        --stage1-factors 1 1 1 --stage2-factors 1000 1 10)
    WAIT=("--dependency=afterok:$FIRST" --kill-on-invalid-dep=yes)
fi
[ "$PHASE" = 1 ] && exit 0
for VARIANT in ${DUALECTIC_FITS:-sr n2 n3 n4}; do
    case "$VARIANT" in
        sr) NMAX=0 ;;
        n2 | n3 | n4) NMAX=${VARIANT#n} ;;
        *) echo "$0: unknown fit $VARIANT" >&2; exit 1 ;;
    esac
    submit "$DATASET-$VARIANT" "$TIME2" "${WAIT[@]+"${WAIT[@]}"}" -- "$DATASET" \
        --n-max "$NMAX" --l-max 5 --init "$ROOT/$DATASET-phase1/best.pt" \
        --epochs "$EPOCHS2" --lr 1e-3 --lr-readout 1e-3 --weights 1000 100 10 --stage2 0 \
        > /dev/null
done
