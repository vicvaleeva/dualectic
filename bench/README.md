# Benchmark of the paper

The section on numerical results of the paper: the series truncated at n = 4 against pseudo-MBD on
supercells of two cells, accuracy and cost. Run from the root of the clone.

| file | content |
|---|---|
| `cells.py` | the two unit cells: water (192 atoms, read from `data/water64.txt`) and the nanotube bundle (96 atoms, built) |
| `pseudo_mbd.py` | the pseudo-MBD reference of a periodic supercell, with its exact ring terms and their forces |
| `scaling.py` | the runner: one record per model setting and size, and per reference |
| `timing.py` | timing and the environment stored with each record |
| `results/` | the records behind the paper |
| `jobs/` | Slurm jobs: `setup_env.sh` (once), `results_scaling.sh` (the benchmark), `train_fit.sh` and `train_all.sh` (the phosphorus fits) |

## Run

```sh
python -m bench.scaling bench/results/scaling_water_cuda.json --system water --device cuda
python -m bench.scaling bench/results/scaling_nanotube_cuda.json --system nanotube --device cuda
python -m scripts.paper.tab_scaling
```

`bench.scaling` runs supercells m = 1, 2, 4, 8, 16 (up to 786 432 atoms for water and 393 216 for
the bundle), l_max 4 to 8, rank 16, float64, each point in its own process within a time budget.
The reference is pseudo-MBD of the same supercell on a grid of 16/m points per direction; the unit
cell is also run on the grids 1, 2, 4, 8 and 12, which gives the error of each coarser grid
against the grid 16. For more reference times, the reference step alone (no ring terms) is also
timed on the supercells 1×1×2, 1×2×2, 2×2×4, 2×4×4 and 4×4×4 at the same density of grid points,
and on all seven supercells at the coarser densities of the unit-cell grids 8, 4 and 2. A point
that runs out of memory or time is recorded as
such, and the larger sizes of its series are skipped. The file is written after every point, and
a rerun continues where it stopped. `--again` runs the model points again and keeps the
references. Reference arrays are cached in
`~/.cache/dualectic/bench/scaling` (or `$DUALECTIC_BENCH_CACHE/scaling`). `--help` lists the
options. A quick check on a CPU, about 5 minutes: `--system nanotube --device cpu --max-m 1
--l-max 4`; the references of the water unit cell take well over 20 minutes on a CPU.

`scripts.paper.tab_scaling` measures nothing: it reads the two records and writes to
`paper/generated/` the body of Table tab:errors (`tab_errors.tex`), the coordinates of Figure
fig:timing (`fig_timing.tex`), the reference on the coarser grids (`tab_grids.tex`: cost of the
unit cell and errors against the grid 16; `fig_timing_grids.tex`: its times) and every number of
the section at full precision (`tab_scaling.json`).

## Hardware and time

The records in `results/` were made on one NVIDIA H100 80GB GPU (PyTorch 2.14.1, CUDA 13.2, one
CPU thread). The processes of all points took 45 minutes for water and 26 minutes for the bundle
in total, by their `wall` fields. On a Slurm cluster:

```sh
bash bench/jobs/setup_env.sh                                  # once, on a login node
sbatch --account=ACCOUNT bench/jobs/results_scaling.sh        # both systems
```
