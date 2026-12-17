"""Liquid phosphorus at fixed density and temperature (NVT).

State point of the molecular liquid of V. L. Deringer, M. A. Caro, G. Csanyi, Nat. Commun. 11,
5461 (2020): 1.5 g/cm^3, 1000 K. The run starts from packed P4 molecules, or with --start from
the last frame of an earlier run, brought to --density with rigid molecules and repeated
--repeat times along each axis. A Langevin run of --equil-ps in RUN/start comes first, then
Bussi's thermostat (100 fs; G. Bussi, D. Donadio, M. Parrinello, J. Chem. Phys. 126, 014101
(2007), as implemented in ASE). The log has energies, temperature, the temperatures of
translation, rotation and vibration of the molecules, pressure (GPa, kinetic term included),
volume and density; frames go to traj.traj. The run directory carries M<n> (M0 for a model
without long range) and "_start" with --start; the run resumes from it.

    python -m simulations.phosphorus nvt --out DIR --model FILE --molecules 496 --ps 30
"""

import argparse

import numpy as np
from ase import Atoms, units
from ase.io import read
from ase.md.bussi import Bussi
from ase.md.langevin import Langevin

from dualectic import Calculator
from simulations import common
from simulations.analysis import block_average, centres, mode_temperatures
from simulations.structures import P_MASS, atoms_per_A3, p4_liquid

G_PER_CM3 = P_MASS * units._amu * 1e3 * 1e24  # one P atom per Angstrom^3, in g/cm^3


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["nvt"])
    common.add_args(p)
    p.add_argument("--capture", action="store_true", help="CUDA graph capture of the step")
    p.add_argument("--molecules", type=int, default=62, help="62: 248 atoms, 496: 1984 atoms")
    p.add_argument("--start", help="trajectory whose last frame starts the run (sets the atoms)")
    p.add_argument("--repeat", type=int, default=1, help="copies of --start along each axis")
    p.add_argument("--density", type=float, default=1.5, help="g/cm^3")
    p.add_argument("--temperature", type=float, default=1000.0)
    p.add_argument("--dt", type=float, default=1.0, help="fs")
    p.add_argument("--ps", type=float, default=50.0, help="length after the Langevin start")
    p.add_argument("--equil-ps", type=float, default=5.0, help="Langevin start")
    p.add_argument("--friction", type=float, default=5.0, help="of the Langevin start, 1/ps")
    p.add_argument("--discard-ps", type=float, default=5.0, help="left out of the averages")
    p.add_argument("--every", type=int, default=10, help="steps between log rows")
    p.add_argument("--frame-every", type=int, default=100)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    return p


def observe(atoms: Atoms, dyn) -> dict:
    """Energies (eV), temperature, pressure (GPa), volume, density (g/cm^3)."""
    e_pot, e_kin = atoms.get_potential_energy(), atoms.get_kinetic_energy()
    v = atoms.get_volume()
    return {
        "e_pot": e_pot,
        "e_tot": e_pot + e_kin,
        "temperature": atoms.get_temperature(),
        **mode_temperatures(atoms),
        "pressure": -atoms.get_stress(include_ideal_gas=True)[:3].mean() / units.GPa,
        "volume": v,
        "density": len(atoms) / v * G_PER_CM3,
    }


def rescale(atoms: Atoms, density: float) -> Atoms:
    """atoms at density, the cell scaled; each molecule (tag) moves with its centre and keeps its
    shape, so no bond is stretched."""
    tags = atoms.get_tags()
    groups = [np.flatnonzero(tags == k) for k in np.unique(tags)]
    scale = (len(atoms) / atoms_per_A3(density) / atoms.get_volume()) ** (1 / 3)
    out = atoms.copy()
    out.calc = None
    out.set_cell(atoms.cell * scale, scale_atoms=False)
    for m, c in zip(groups, centres(atoms, groups), strict=True):
        whole = atoms.positions[m[0]] + atoms.get_distances(m[0], m, mic=True, vector=True)
        out.positions[m] = c * scale + whole - c
    return out


def start(args: argparse.Namespace, rng: np.random.Generator) -> Atoms:
    """Packed P4 molecules, or the last frame of --start (tags kept) at --density (rescale),
    repeated --repeat times along each axis, with Maxwell-Boltzmann momenta at the temperature."""
    if args.start is None:
        atoms = p4_liquid(args.molecules, atoms_per_A3(args.density), args.seed)
    else:
        atoms = rescale(read(args.start, index=-1), args.density)
        n, tags = len(atoms), np.unique(atoms.get_tags(), return_inverse=True)[1]
        atoms = atoms.repeat(args.repeat)
        atoms.set_tags(
            np.tile(tags, len(atoms) // n) + np.arange(len(atoms)) // n * (tags.max() + 1)
        )
    common.thermalize(atoms, args.temperature, rng)
    return atoms


def nvt(args: argparse.Namespace, model, species: list[str], out) -> dict:
    """One fixed-cell run; mean pressure, energy and temperature after --discard-ps. The
    Langevin start: Bussi's thermostat sets the total kinetic energy only, and the vibrations of
    P4 exchange heat with the motion of the molecules within about 12 ps."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    atoms = start(args, rng)
    atoms.calc = Calculator(model, species=species, capture=args.capture)
    dt, tdamp = args.dt * units.fs, 100 * units.fs
    friction = args.friction / (1000 * units.fs)
    common.run(
        atoms,
        lambda a: Langevin(a, dt, temperature_K=args.temperature, friction=friction, rng=rng),
        int(round(args.equil_ps * 1000 / args.dt)),
        out / "start",
        args.every,
        observe,
        checkpoint_every=args.checkpoint_every,
    )
    common.run(
        atoms,
        lambda a: Bussi(a, dt, args.temperature, tdamp, rng=rng),
        int(round(args.ps * 1000 / args.dt)),
        out,
        args.every,
        observe,
        args.frame_every,
        checkpoint_every=args.checkpoint_every,
    )
    rows = [r for r in common.read_log(out) if r["time_fs"] > args.discard_ps * 1000]
    result = {"density": args.density, "temperature": args.temperature, "atoms": len(atoms)}
    if len(rows) >= 20:
        for key in ("pressure", "e_pot", "temperature"):
            result[key], result[key + "_error"] = block_average(np.array([r[key] for r in rows]))
    common.write_json(out / "summary.json", result)
    return result


def main(argv: list[str] | None = None) -> dict:
    args = parser().parse_args(argv)
    common.setup(args)
    model, species = common.load_model(args)
    label = f"M{model.n_max if model.long_range else 0}"
    if args.start is not None:
        args.molecules = len(read(args.start, index=-1)) // 4 * args.repeat**3
    name = f"{label}_{4 * args.molecules}atoms_{args.temperature:g}K_seed{args.seed}"
    name += "_start" if args.start is not None else ""
    result = nvt(args, model, species, args.out / f"nvt_{args.density:g}_{name}")
    print(result)
    return result


if __name__ == "__main__":
    main()
