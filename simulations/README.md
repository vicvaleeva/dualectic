# Simulations

The three molecular-dynamics runs of the paper, each with the separately trained phosphorus fits
as built: `n2`, `n3`, `n4` (ACE plus the ring series up to order 2, 3, 4) and `sr` (ACE alone).
`FITS` is [`simulations/fits`](fits/README.md), which holds `phosphorus-n2/best.pt`, ...,
`phosphorus-sr/best.pt`; `OUT` is a directory outside the clone. Commands run from the root of the clone; `ACCOUNT` and `TIME` are placeholders.

| script | what it shows |
|---|---|
| `ribbon_box.py` | A ribbon in a fixed-volume box whose shape is free picks sheets (edges meet) or stacks (faces meet): 160 periods, 3,840 atoms, 10 K, 2 fs, tilt held. `--strength` scales the order-2 weight. |
| `slot.py` | A flake on a rail slides into a slot between two ribbons or out between two sheets: 1,032 atoms, 10 K, 2 fs, walls and sheets fixed, the flake's rotations held. `--strength` scales all of E_LR. |
| `phosphorus.py` | The molecular liquid at 1.5 g/cm³ and 1000 K (NVT): pressure, energy and the temperatures of the molecular modes, Langevin start of 5 ps, then Bussi. |
| `analyse.py` | `liquid`: block averages, g(r), intact P4, energy and pressure per ring order on the same frames; `outcomes`: outcome shares and times of ribbon or slot runs. |
| `timing.py`, `jobs/timing.sh` | Short GPU runs of all three with each fit: seconds per step, start, memory, drift, hours of a production run. |
| `jobs/md.sh`, `jobs/seeds.sh` | Slurm jobs: one run on one GPU; several seeds and strengths of one fit side by side on one GPU. |

Every run directory holds `log.csv`, `traj.traj`, `checkpoint.pkl` and, at the end,
`summary.json`. Ribbon and slot runs go to `OUT/M<n>_x<strength>_seed<seed>/`, for example
`M3_x1_seed0`; liquid runs to `OUT/nvt_1.5_M<n>_<atoms>atoms_1000K_seed0[_start]/` (`M0` for
`sr`).

## Runs of the paper

Ribbon box, seeds 0 to 9 of `n2`, `n3`, `n4` at strength 1, and of `n2` also at 0.6 and 1.3.
The first run of a fit relaxes the start and writes `start.npz`; the others read it.

```bash
for fit in n3 n4; do
    sbatch --account=ACCOUNT --time=TIME simulations/jobs/seeds.sh ribbon_box "0 1 2 3 4 5 6 7 8 9" "1" \
        --out OUT/ribbon/$fit --model FITS/phosphorus-$fit/best.pt --start OUT/ribbon/$fit/start.npz
done
sbatch --account=ACCOUNT --time=TIME simulations/jobs/seeds.sh ribbon_box "0 1 2 3 4 5 6 7 8 9" "0.6 1 1.3" \
    --out OUT/ribbon/n2 --model FITS/phosphorus-n2/best.pt --start OUT/ribbon/n2/start.npz
```

One run alone: `python -m simulations.ribbon_box --out OUT/ribbon/n3 --model
FITS/phosphorus-n3/best.pt --start OUT/ribbon/n3/start.npz --seed 0`.

Slot, the same seeds, fits and strengths; the relaxed start is kept in `OUT/slot/<fit>/start_<hash>.npz`.

```bash
for fit in n3 n4; do
    sbatch --account=ACCOUNT --time=TIME simulations/jobs/seeds.sh slot "0 1 2 3 4 5 6 7 8 9" "1" \
        --out OUT/slot/$fit --model FITS/phosphorus-$fit/best.pt
done
sbatch --account=ACCOUNT --time=TIME simulations/jobs/seeds.sh slot "0 1 2 3 4 5 6 7 8 9" "0.6 1 1.3" \
    --out OUT/slot/n2 --model FITS/phosphorus-n2/best.pt
```

Liquid, `sr`, `n2`, `n3`, `n4`, each from the last frame of a settled 1,984-atom run (`SETTLED`,
its `traj.traj`), rescaled to 1.5 g/cm³ with rigid molecules and repeated twice along each axis
(15,872 atoms), 5 ps of Langevin start, then 30 ps:

```bash
for fit in sr n2 n3 n4; do
    sbatch --account=ACCOUNT --time=TIME simulations/jobs/md.sh phosphorus nvt --out OUT/liquid \
        --model FITS/phosphorus-$fit/best.pt --start SETTLED/traj.traj --repeat 2 --ps 30 --capture
done
```

A settled 1,984-atom run comes from packed molecules: `python -m simulations.phosphorus nvt --out
OUT/liquid --model FITS/phosphorus-sr/best.pt --molecules 496 --ps 30 --capture`.

## Resume

Every script resumes from `checkpoint.pkl` in its run directory: submit the same command again.
`seeds.sh` skips finished runs and resumes the others. Ribbon runs resume bit for bit on the CPU.

## Analysis

```bash
python -m simulations.analyse outcomes OUT/ribbon   # OUT/ribbon/outcomes.csv
python -m simulations.analyse outcomes OUT/slot
python -m simulations.analyse liquid OUT/liquid/nvt_1.5_M4_15872atoms_1000K_seed0_start \
    --skip-ps 5 --model FITS/phosphorus-n4/best.pt --device cuda
```

`common.read_log(RUN)` reads the log of any run as a list of rows.

## Timing

```bash
sbatch --account=ACCOUNT simulations/jobs/timing.sh FITS OUT/timing   # OUT/timing/timing_summary.csv
```
