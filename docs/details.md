# Details

Method, settings, training options, units, limits and tests. The [README](../README.md) has the examples
to start from; the code here continues from them.

## Method

Each atom j carries a dipole **polarisability** α_j (how strongly an electric field displaces its
electrons, in volume units) and one harmonic oscillator of frequency ω0. The α_j are fixed within
one evaluation of the energy but not in general: they are either given as input, or, in a trained
model, predicted by the ACE from the surroundings of each atom, so that they change as the atoms
move. The oscillators are coupled by dipole fields damped by a Gaussian of width 1/η. The energy
of the coupled oscillators is expanded in rings: a **ring of order n** is a closed loop of n
couplings through n atoms. ***dualectic*** keeps the orders n = 2, 3, 4, and optionally more
([Larger rings](#larger-rings)):

    E_LR = -(ω0 / 2π) Σ_{n=2}^{n_max} κ_n s_n E_n,    κ_n = ∫_0^∞ dx / (1 + x²)^n,

where E_n sums the rings of order n weighted by the polarisabilities and s_n = 1/n (learnable in
training). Order 2 is the pairwise term; orders 3 and above are the many-body terms. Every E_n is
evaluated with fast Fourier transforms on a **mesh** (a regular grid over the cell, as in
particle-mesh Ewald), from coefficients that are computed once and shipped with the package;
above about 10⁴ atoms the cost is proportional to the number of atoms.

**pseudo-MBD** is the exact reference: it diagonalises the same coupled oscillators without
truncating the series. Its cost grows as N³; it is included to check small cells.

## Slabs, wires and molecules

`Calculator` takes the periodic directions from `atoms.pbc`. Polarisabilities are one number for all
atoms, one per element, or one per atom. A finite system can also use direct sums over all pairs
instead of a mesh (`direct=True`, cost N²); `PseudoMBD` takes `kgrid=(1, 1, 1)` there.

```python
from ase.build import fcc111

benzene = molecule("C6H6")  # pbc False: finite
for calc in (Calculator(model, alpha=8.6), Calculator(model, alpha=8.6, direct=True)):
    benzene.calc = calc
    print(benzene.get_potential_energy())  # eV

slab = fcc111("Ar", size=(2, 2, 3), a=5.26, vacuum=10.0)  # pbc (True, True, False)
slab.calc = Calculator(model, alpha={"Ar": 11.1})
print(slab.get_potential_energy(), slab.get_stress())
```

## Choosing the settings

**l_max** is the angular cutoff: the highest degree of the spherical harmonics in the expansion of
the ring kernels of orders 3 and 4. **rank** is the rank of the compressed (low-rank) form of
their coefficients. The accuracy figures are from the paper, against pseudo-MBD in float64 for
liquid water and a bundle of carbon nanotubes; times are one evaluation of energy and forces on
one NVIDIA H100 at the largest size that fit (98 304 to 786 432 atoms).

| setting | default | how to choose |
|---|---|---|
| `n_max` | 4 | 2 is the pairwise term alone. Truncating at 4 changed the energy by -0.58 % (water) and -2.0 % (bundle), the forces by 1.3 % and 2.1 % of their root mean square. 5 and more add larger rings ([below](#larger-rings)). |
| `l_max` | 8 (`RadialBasis`), 5 (training) | Error of the forces apart from the truncation: 0.56 / 0.61 % (water / bundle) at 4, 0.20 / 0.12 % at 8; of the energy at most 0.051 %. Time: 1.9, 2.8, 5.1, 9.4, 15 µs/atom for l_max 4 to 8. |
| `rank` | 16 | As in the paper. `None` uses the uncompressed coefficients; `scripts/precompute/make_factors.py` makes other ranks. |
| η, ω0 | 1/η = 2.5 Å, ω0 = 0.43 Ha | The paper's values; the shipped coefficients hold for every η. Learned in training. |
| α | none | Free-atom values: P. Schwerdtfeger and J. K. Nagle, Mol. Phys. 117, 1200 (2019); screening in molecules and solids makes them smaller (A. Ambrosetti et al., J. Chem. Phys. 140, 18A508 (2014)). The paper uses H 4.5, O 5.3 and, screened, C 8.6 bohr³; the phosphorus fits start from P 21 bohr³ (`scripts/train/configs.py`). A starting point in training. |
| kernels | `fused="auto"` | Warp kernels on CUDA if `warp-lang` is installed, else PyTorch. Training (`create_graph=True`) uses plain PyTorch. |
| dtype | float64 | `model.to(dtype=torch.float32)`: on the quick-start box the energy changed by 1e-7 relative. |
| CUDA graph | off | `Calculator(..., capture=True)` replays a step as a CUDA graph; three periodic directions; one recording serves cells up to 5 % longer. |

**Check the spectral interval.** The series converges only if the spectral interval lies inside
(-1, 1); dense, polarisable systems come close to -1. A first estimate of the lower end is
-(8π/3) ρ ᾱ, with ρ the number of atoms per volume and ᾱ the mean polarisability (paper: -0.59
for water and -0.91 for the bundle, where pseudo-MBD gives -0.60 and -0.96). Then check a small
cell with pseudo-MBD. In graphite, C at 8.6 bohr³ lies just outside:

```python
import math

from ase.lattice.hexagonal import Graphite
from ase.units import Bohr

graphite = Graphite("C", latticeconstant={"a": 2.46, "c": 6.70})
rho = len(graphite) / graphite.get_volume()  # 1/Angstrom^3
for c in (8.6, 6.0):  # bohr^3
    estimate = -8 * math.pi / 3 * rho * c * Bohr**3
    check = PseudoMBD(alpha={"C": c}, kgrid=(6, 6, 2))
    print(c, estimate, check.get_property("spectral_interval", graphite))
# 8.6: estimate -1.22, interval [-1.016, 0.517]; 6.0: estimate -0.85, interval [-0.709, 0.360]
```

If the interval reaches -1, the series diverges and the ring terms no longer approximate
pseudo-MBD (which exists only while the upper end lies below 1). Then use smaller, screened
polarisabilities; or fit to data, where the learned s_n fit the truncated series rather than sum
it (`--order-weights`: starting n s_n, `--delta`: how far they move); or use `--n-max 2`.

## Larger rings

`n_max=5` (in training `--n-max 5`) adds the rings through five atoms, `n_max=6` those through
six, and so on. The paper does not use them.

```python
model = Dualectic(RadialBasis(l_max=4), n_max=5)  # rank_high=12 is the default
```

**Tables.** Every order from 5 reads its own table of compressed coefficients (factors). Order 5
at rank 12 is shipped for l_max up to 4. Any other order, l_max or rank you compute once:

```sh
export DUALECTIC_DATA=~/dualectic-data   # optional: where your tables are kept
python scripts/precompute/make_ring_factors.py fit work --order 6 --rank 12 --l-max 2
python scripts/precompute/make_ring_factors.py assemble work --order 6 --rank 12 --l-max 2
```

`fit` writes one result file per group of channels into the directory `work`; it can be stopped
and run again, and `--shard i/n` splits the work over n jobs of one core each. It computes the
coefficients of one group, compresses them and drops them, so the uncompressed coefficients are
never stored. `assemble` writes the table to `$DUALECTIC_DATA` if that is set, otherwise into
the installed package. A table made at one l_max serves every smaller l_max. After that,
`Dualectic(RadialBasis(l_max=2), n_max=6)` and `--n-max 6 --l-max 2` find it. `rank_high=` and
`--rank-high` choose another rank; it is one rank for all orders from 5, so `n_max=6` needs the
tables of orders 5 and 6 at that rank.

**Size of the job.** The number of channels grows quickly with the order and with l_max, and
before compression a channel of order n holds 16^(n-1) numbers (8 MB at order 6, 134 MB at
order 7, 2 GB at order 8):

| channels | l_max 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| order 5 | 10 | 55 | 204 | 585 | 1,406 |
| order 6 | 26 | 327 | 2,212 | 10,113 | |
| order 7 | 76 | 2,177 | 26,712 | | |
| order 8 | 232 | 15,465 | | | |

Order 5 at rank 12: the fits took about 4 core-hours at l_max 4, 6 at l_max 5 and 36 at l_max 8
(the time to compute the coefficients comes on top), with 8 GB of memory per job at l_max 8.
Order 6 at rank 12 and l_max 1 (26 channels) took 68 core-minutes with `--steps 1000` and 1.8 GB
of memory per job, on a laptop that ran other jobs at the same time. Not run: l_max 2 has 13
times as many channels and l_max 4 390 times as many, so expect at least 15 and 450 core-hours
(estimates from the channel counts); and order 7, where one channel is 16 times larger again.

`--steps` (on `fit` and `assemble`, default 20,000) limits the steps of each fit. Some channels
never converge and run to the limit, which from order 6 takes most of the time: one such channel
took 23 minutes at the default and 2 minutes with `--steps 1000`, with the same error to three
digits. The shipped order-5 table was made with the default.

Orders from 6 run in plain PyTorch, without the faster kernels of the lower orders.

## Training

Structures must be periodic in all three directions or in none. Use the trained model with the
same periodicity: a slab in a cell with vacuum stays periodic in all three directions, since with
`pbc` (True, True, False) the pairwise term loses its images across the vacuum and the energy
changes.

The run directory holds `best.pt` (lowest validation loss of the last stage), `best_stage1.pt`
(that of stage 1), `checkpoint.pt` (continue with `--resume`) and `log.jsonl` (one line per
epoch). `evaluate` prints root mean square errors per group (`config_type` in the file) next to a
baseline of per-element constant energies. Stage 1 (the first 3/4 of the epochs, or until
`--patience` runs out) weights energies by 0.1 and forces by 10; stage 2 raises the energy weight to
3 and lowers the learning rates by 10 (`--stage2`, `--stage1-factors`, `--stage2-factors`,
`--stage2-lr`).

| option | default | meaning |
|---|---|---|
| `--alpha EL=BOHR3 ...` | required unless `--n-max 0` | starting polarisability per element, bohr³ |
| `--n-max` | 4 | last ring order; 2 pairwise only; 0 trains the ACE alone; from 5 each order needs its table for `--l-max` ([Larger rings](#larger-rings)) |
| `--rank-high` | 12 | rank of the tables of orders 5 and above |
| `--l-max` | 5 | angular cutoff of the rings |
| `--ace C,R,L,NU,RANK,CUT` | 16,8,3,3,8,5.0 | ACE channels, radial functions, l_max, correlation order, rank, cutoff (Å) |
| `--valid FILE`, `--valid-fraction` | 0.05 | validation structures |
| `--group-weights G=W ...` | none | loss weight per group |
| `--epochs`, `--batch-size` | 100, 8 | epochs, structures per step |
| `--devices`, `--workers` | cpu, 0 | devices and worker processes, see below |
| `--dtype` | float64 | or float32 |

**More than one GPU.** `--workers W --devices cuda:0,cuda:1` splits every batch over W processes,
worker k on device k modulo the number of devices; the result differs from one process only by
rounding. Molecular dynamics with a trained model runs on one device.

From Python: `train.data.read` makes training frames, `train.new_model` a model and
`train.train_model` trains it with a `train.Settings` (the options of the command).

## Units

| quantity | ASE calculators, training command | `Dualectic` in PyTorch |
|---|---|---|
| positions, cell | Å | Å |
| **polarisability α** | **bohr³** | **Å³** (1 bohr³ = 0.148 Å³) |
| energy, forces | eV, eV/Å | eV, eV/Å |
| stress | eV/Å³, Voigt order | eV/Å³, [3, 3] |
| η | 1/Å | 1/Å |
| ω0 | Hartree (`PseudoMBD`, `--omega0`) | eV |

Stress: (1/V) dE/dε for a symmetric strain ε of positions and cell, as in ASE. Arguments and
shapes of every function: its docstring.

## Limits

- One frequency ω0 for all atoms; the damping does not depend on the elements; no
  self-consistent screening (polarisabilities are inputs, or learned).
- The series is truncated at n = 4 (or 5) and diverges where the spectral interval reaches -1.
- Non-periodic directions: orders 3 and above use a padded periodic cell; only the pairwise term is in
  free space. Training takes structures periodic in all directions or in none.
- `PseudoMBD` handles periodic cells, slabs and finite systems, not wires.
- Devices: CPU and CUDA. Apple MPS does not work (no float64).

## Tests

`pip install -e ".[dev]"`, then `pytest -m "not slow"`, or `pytest` for all. `tests/test_readme.py`
runs the examples of this page and of the README.
