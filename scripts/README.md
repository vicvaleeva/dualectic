# Scripts

Run from the root of the clone, after `pip install -e .`.

## `paper/`: the numbers of the paper

Every script computes the values of one table, figure or statement and writes them under
`paper/generated/`; `manifest.toml` lists each printed number with the script that computes it.

```sh
python -m scripts.paper.run_all                # every script, compared with the printed values
python -m scripts.paper.run_all --skip-slow    # without tab_radial and radial_checks
python -m scripts.paper.tab_angular            # one script: prints its values
```

`run_all` prints one line per value (printed, computed, ok or MISMATCH). All scripts run on a CPU;
without the two slow ones they take seconds. `tab_radial` and `radial_checks` evaluate the radial
errors by quadrature and take longer. `tab_scaling` reads the records of `bench/results/`.

| script | paper |
|---|---|
| `closed_forms.py` | τ² and c_∞; caption of Figure fig:far_centres |
| `tab_angular.py`, `degree_condition.py` | Table tab:angular and the degree condition after it |
| `series_growth.py` | growth of the series before Table tab:radial |
| `tab_radial.py`, `condition_numbers.py`, `radial_checks.py` | Table tab:radial and Appendix app:radial_test |
| `section43.py` | statements (a) to (c) of Section subsec:parameters |
| `fig_patterns.py` | Figure fig:patterns |
| `tab_scaling.py` | Table tab:errors, Figure fig:timing and the numbers of Section sec:results, from the records of `bench/` (see [`bench/README.md`](../bench/README.md)) |
| `truncation.py`, `radial_error.py` | the mathematics these scripts share |

## `precompute/`: the shipped coefficients

```sh
python scripts/precompute/make_coefficients.py    # src/dualectic/data/coefficients_*.npz
python scripts/precompute/make_factors.py --rank 16 --threads 2
```

`make_coefficients.py` computes the coefficients of the ring orders 3 and 4 for l_max up to 8;
`make_factors.py` compresses them to the given rank. On another
platform it can end in other local minima, with slightly different errors (one channel: 0.0176 on
Linux against 0.0180 as shipped, from macOS); the paper uses the shipped files. Each file stores its provenance; the
recorded times are 3.4 s for the coefficients and 2.7 hours with 2 threads for the rank-16 factors.

Every ring order from 5 has its own table, computed and compressed one group of channels at a
time; the uncompressed coefficients are not stored:

```sh
python scripts/precompute/make_ring_factors.py fit OUT --order 5 --rank 12 --l-max 4    # OUT: a work directory
python scripts/precompute/make_ring_factors.py assemble OUT --order 5 --rank 12 --l-max 4
```

`fit` can be rerun (finished groups are skipped) and split over the tasks of a job array with
`--shard $SLURM_ARRAY_TASK_ID/N`, one core each; `assemble` then writes
`factors5_*_r12.npz` (`factors6_*` for `--order 6`, and so on) to `$DUALECTIC_DATA` if set, else
to `src/dualectic/data/`. The shipped file is order 5 at rank 12 up to l_max 4 (4.3 core-hours of
fits). See [Larger rings](../docs/details.md#larger-rings).

## `train/`: the phosphorus fits

ACE plus long range fitted to the phosphorus data of V. L. Deringer, M. A. Caro and G. Csányi,
Nat. Commun. 11, 5461 (2020), which are fetched once into `~/.cache/dualectic/`:

```sh
python -m scripts.train.fit phosphorus --fetch-only
python -m scripts.train.fit phosphorus --out runs/p-n4 --n-max 4
python -m scripts.train.evaluate runs/p-n4/best.pt
```

`fit` takes the options of `python -m dualectic.train`; `evaluate` gives the errors per group on
the validation and test frames, the P4 dimer scans and the exfoliation curves. The fits used in
`simulations/` were trained by `bench/jobs/train_all.sh`, one Slurm job on one GPU each, and are
stored in [`simulations/fits/`](../simulations/fits/README.md).
