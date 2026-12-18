# ***dualectic***

## Citation

V. Valeeva, *Ewaldian Dualectics*, [arXiv:2612.28211](https://arxiv.org/abs/2612.28211) (2026).

## About

***dualectic*** brings **long-range many-body dispersion** (van der Waals forces) to large atomistic
simulations.

Dispersion is a collective effect: how two atoms attract each other depends on all the atoms around
them. The usual corrections add up pairs of atoms and miss this. ***dualectic*** does not:

- **Many-body:** atoms interact in pairs, threes and fours, not in pairs alone.
- **Long-range:** there is no distance cutoff, so the interactions reach across gaps, between layers
  and through the whole crystal.
- **Fast:** the cost grows in proportion to the number of atoms, and hundreds of thousands of atoms
  fit on one GPU.

It can decide the outcome: in two [phosphorus simulations](simulations/README.md), the model trained
with pairs alone moves the wrong way, at every pair strength we tried. The models trained with
threes and fours move the right way, as the exact many-body calculation does.

It has two parts:

- **Dispersion**, the long-range part. It works without training.
- **ACE** (atomic cluster expansion), the short-range part. This is a machine-learned potential for
  everything that happens between nearby atoms, such as chemical bonds. It has to be trained on your
  data.

You can use it to

- compute the dispersion energy, forces and stress of a structure (dispersion only),
- add dispersion to a potential you already have (dispersion only),
- train a complete potential, short range and long range together (ACE and dispersion).

It runs in PyTorch on CPUs and NVIDIA GPUs, and works with [ASE](https://ase-lib.org).

## Install

You need Python 3.11 or newer. From a clone of this repository:

```sh
pip install -e .
pip install -e ".[warp]"    # optional: faster on NVIDIA GPUs
```

## Compute the dispersion energy

The only input besides the structure is the **polarisability** of each element: how easily its
electrons are displaced. Here is a box of 27 water molecules:

```python
from ase.build import molecule

from dualectic import Calculator, Dualectic, RadialBasis

water = molecule("H2O")
water.cell, water.pbc = [3.1, 3.1, 3.1], True
atoms = water.repeat(3)

alpha = {"H": 4.5, "O": 5.3}  # polarisabilities in bohr^3
model = Dualectic(RadialBasis(l_max=4))
atoms.calc = Calculator(model, alpha=alpha)

print(atoms.get_potential_energy())  # -1.220 eV
print(atoms.get_forces())  # eV/Angstrom
print(atoms.get_stress())  # eV/Angstrom^3
```

Crystals, slabs and molecules work the same way. To use a GPU, move the model there first:
`model.to("cuda")`.

## Check that it applies to your system

The method is a series, and in very dense or polarisable materials the series breaks down. Check a
small cell once: both numbers printed here must lie between -1 and 1.

```python
from dualectic import PseudoMBD

exact = PseudoMBD(alpha=alpha, kgrid=(4, 4, 4))
print(exact.get_property("spectral_interval", atoms))  # -0.58, 0.29: fine
```

`PseudoMBD` computes the same model without the series. It is exact but slow, so it is meant for
small cells.

If a number falls outside, you can still [train a potential](#train-a-potential-on-your-data): the
weight of each term is then fitted to your data instead of taken from the series. Without training,
see [Choosing the settings](docs/details.md#choosing-the-settings).

## Add dispersion to another potential

Sum the two with ASE. The other potential must not already contain dispersion. TIP3P stands in for
your potential here:

```python
from ase.calculators.mixing import SumCalculator
from ase.calculators.tip3p import TIP3P

atoms.calc = SumCalculator([TIP3P(rc=4.5), Calculator(model, alpha=alpha)])
print(atoms.get_potential_energy())
```

## Train a potential on your data

You need a file of structures with energies and forces, in any format that ASE reads. The ACE and
the dispersion are trained together, and the energy is the sum of the two.

For each atom, the ACE looks at the neighbours within a cutoff (5 Å by default) and predicts two
things:

- the **short-range energy** of the atom,
- its **polarisability**, which goes into the dispersion. So the polarisabilities are learned too,
  and depend on the surroundings of each atom.

<details>
<summary>No data at hand? Make a small test file.</summary>

```python
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

rng = np.random.default_rng(0)
frames = [water.repeat(3) for _ in range(12)]
for frame in frames:
    frame.positions += rng.normal(0.0, 0.05, frame.positions.shape)
    frame.calc = TIP3P(rc=4.5)
    energy, forces = frame.get_potential_energy(), frame.get_forces()
    frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
write("train.xyz", frames[:10])
write("test.xyz", frames[10:])
```

</details>

```sh
python -m dualectic.train train.xyz --out run --alpha H=4.5 O=5.3 --l-max 4 --epochs 3 \
    --valid-fraction 0.2 --ace 8,6,2,2,4,4.0
python -m dualectic.train evaluate run/best.pt test.xyz
```

- `--alpha` gives the starting polarisabilities in bohr³.
- `--ace` sets the size of the ACE; the last number is its cutoff in Å.
- `--n-max 0` trains the ACE alone, without dispersion. `--alpha` is then not needed.

The settings above are tiny, to try the command out. For a real fit, start from the defaults by
leaving out everything after `--alpha`. All options are explained in
[Training](docs/details.md#training).

## Run dynamics with the trained potential

```python
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet

from dualectic import train

trained, species, e0, _ = train.load("run/best.pt")
frame = read("test.xyz", index=0)
frame.calc = Calculator(trained, species=species)

MaxwellBoltzmannDistribution(frame, temperature_K=300)
VelocityVerlet(frame, timestep=0.5 * units.fs).run(5)
```

The energies leave out a constant per element, `e0`. It does not affect the forces; add it only to
compare with the energies in your data. For a GPU: `train.load("run/best.pt", device="cuda")`.

## Use it inside your own PyTorch model

Use this if your own network predicts the polarisabilities and you want to train it through the
dispersion energy. **Here polarisabilities are in Å³, not bohr³** (1 bohr³ = 0.148 Å³).

```python
import torch

positions = torch.tensor(atoms.get_positions())
cell = torch.tensor(atoms.get_cell().array)
element = torch.tensor([{"H": 0, "O": 1}[s] for s in atoms.symbols])

per_element = torch.tensor([0.67, 0.79], dtype=torch.float64, requires_grad=True)  # your network
energy, forces, stress = model(positions, cell, alpha=per_element[element], create_graph=True)

loss = forces.pow(2).mean()  # your loss
loss.backward()
print(per_element.grad)
```

For a batch of structures, join their atoms and say which structure each one belongs to:

```python
energies, forces, stresses = model.forward_batch(
    torch.cat([positions, positions]),
    torch.tensor([0] * len(atoms) + [1] * len(atoms)),  # structure of each atom
    torch.stack([cell, 1.02 * cell]),  # one cell per structure
    alpha=per_element[element].repeat(2),
)
```

## Include larger rings

The dispersion energy is a sum over **rings**: closed loops through 2, 3, 4, ... atoms. Rings of
up to four atoms are included by default. `n_max` sets the largest ring:

```python
model = Dualectic(RadialBasis(l_max=4), n_max=5)  # rings of up to five atoms
```

Each ring size from five atoms reads its own **table** of compressed coefficients. The table for
five atoms comes with the package, for `l_max` up to 4. Every other table you compute once,
here for rings of six atoms at `l_max` 2:

```sh
export DUALECTIC_DATA=~/dualectic-data    # the folder where your tables are kept
python scripts/precompute/make_ring_factors.py fit work6 --order 6 --rank 12 --l-max 2 --steps 1000
python scripts/precompute/make_ring_factors.py assemble work6 --order 6 --rank 12 --l-max 2 --steps 1000
```

- `fit` does the work and writes its results into the folder `work6`. It can be stopped and
  started again, and `--shard i/n` splits it over n jobs. This is a long job: with `--l-max 1`
  it took about one core-hour, and `--l-max 2` has 13 times as much to do.
- `--steps 1000` limits the length of each fit, which saves most of the time for little loss of
  accuracy. Give both commands the same value.
- `assemble` writes the table (a few MB) into `$DUALECTIC_DATA`. Only this compressed table is
  stored; the uncompressed coefficients are computed in pieces and dropped.
- A table made for one `l_max` also serves every smaller `l_max`.

With `DUALECTIC_DATA` set, the model finds the table:

```python
model = Dualectic(RadialBasis(l_max=2), n_max=6)  # rings of up to six atoms
```

To train with it, add `--n-max 6 --l-max 2` to the training command above.

`n_max=6` needs the tables for five and six atoms, `n_max=7` those for five, six and seven, and
so on. The tables grow quickly with the ring size and with `l_max`: see
[Larger rings](docs/details.md#larger-rings) for the measured costs before you start a long
run.

## Good to know

- Training takes structures that are periodic in all directions or in none.
- Apple GPUs do not work.

[docs/details.md](docs/details.md) has the method, every setting, the units, the measured accuracy
and speed, and the full list of limits.

## The paper

[`scripts/`](scripts/README.md) recomputes the numbers of the paper and trains the phosphorus fits,
[`bench/`](bench/README.md) holds the accuracy and timing runs, and
[`simulations/`](simulations/README.md) the three phosphorus simulations. To check the numbers:

```sh
python -m scripts.paper.run_all --skip-slow
```

## Licence

MIT, see [`LICENSE`](LICENSE). Sources of algorithms, code and data:
[`THIRD_PARTY.md`](THIRD_PARTY.md).
