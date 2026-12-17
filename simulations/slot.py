"""Slot: a black phosphorus flake M slides along x either into a slot between two ribbons or out
between two sheets.

System. Cell periodic in x and y, vacuum along z. Plane z = 0: the wall ribbon L (x in
[0, n_slot A)), which with its y image forms the slot, and the flake M centred in the slot in y
at x = n_slot A + dx. Over x in [n_slot A, (n_slot + n_sheet) A) two sheets (periodic in y) lie
at z = +-(t + h), t the layer thickness, so h is the gap between the facing atom planes of M and
each sheet. Zigzag chains run along x. Pieces: 0 M, 1 L, 2 top sheet, 3 bottom sheet. Default
shape: 1032 atoms, M 8 chains by 6 cells, L 7 chains, sheets 10 cells by 10. The default
h = 11.28 Angstrom lies between the gaps at which the fits of orders 3 and 2 change direction on
the rail (10.97 and about 11.69). Pair term of the slab in free space (Calculator).

Start. The pieces are relaxed by the model at strength 1 (FIRE, all centres and rotations
held) and the sheets shifted along z to restore h; OUT/start_<hash>.npz (hash of the model file
and the options that set the start) keeps the result, so that all seeds and strengths of one fit
share one start. Langevin at --temperature on the model at strength 1 with the same holds
follows, then a Maxwell velocity of M's centre of mass (along x on the rail).

Held fixed (projections of forces and velocities): the centres of mass of L and the sheets; on
the rail (--rail, default) M's centre of mass in y and z; with --hold-rotation (default) the
rotations of M and L and those of the sheets about y, by the Eckart conditions
sum_i q0_i x x_i = 0, q0 the piece's start shape about its centre. After the relaxation L and
the sheets stay fixed (--no-fix-walls frees their bending, which changes the gap by more than
the window in h between the fits). M is flexible and slides along x. The rail and the rotation
hold carry forces larger than the drive along x; a free M would stick to an edge or a sheet.
--strength scales omega0, so all of E_LR.

Integrator: velocity Verlet, ACE and rings every step (--dt 2 fs).

Outputs in OUT/M<n>_x<strength>_seed<seed>/: log.csv (M's displacement dx, dy, dz, its tilt
about y, roll about x and yaw about z in degrees, the smallest M-L and M-sheet distances, the
long-range force on M along x in meV/Angstrom, + towards the sheets, internal temperature,
conserved energy and its change, outcome -1 slot: dx < -cut, +1 sheets: dx > cut, 2 contact,
0 none), traj.traj, checkpoint.pkl (the run resumes from it) and summary.json.

Geometry: black phosphorus, a = 3.3136, c = 4.3763 Angstrom (A. Brown and S. Rundqvist, Acta
Cryst. 19, 684 (1965); numbers only). FIRE: E. Bitzek et al., Phys. Rev. Lett. 97, 170201
(2006).

    python -m simulations.slot --out DIR --model FILE --seed 0
"""

import argparse
import copy
import hashlib
import pickle
import time
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from ase import Atoms, units
from ase.io import Trajectory

from dualectic import Calculator, Dualectic
from simulations import common
from simulations.structures import P_MASS

A, B = 3.3136, 4.3763  # zigzag (x) and armchair (y) lattice constants, Angstrom
LAYER = np.array(  # one layer cell, z centred; atoms 0-1 one chain, 2-3 the next
    [[0.8284, 0.35061, -1.07185], [2.4852, 1.83754, -1.07185],
     [0.8284, 4.02569, 1.07185], [2.4852, 2.53876, 1.07185]]
)  # fmt: skip
THICK = 2 * 1.07185
SHAPE = (8, 6, 7, 10, 10, 10)  # M chains, M cells, L chains, slot cells, sheet cells, y cells
MASS = P_MASS * units._amu / units._e * 1e4  # eV ps^2 / Angstrom^2
KB = units.kB
PBC = (True, True, False)
COLUMNS = (  # log
    "step time_ps dx dy dz tilt roll yaw d_ml d_ms drive temperature e_tot e_change outcome"
).split()
Terms = Callable[[np.ndarray], tuple[float, np.ndarray]]  # x -> energy, forces


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common.add_args(p)
    p.add_argument("--padding", type=float, help="vacuum along z for the mesh, s_max units")
    p.add_argument("--strength", type=float, default=1.0, help="factor on E_LR")
    p.add_argument("--shape", type=int, nargs=6, default=list(SHAPE), help=f"default {SHAPE}")
    p.add_argument("--height", type=float, default=11.28, help="gap h to each sheet")
    p.add_argument("--dx", type=float, default=0.0, help="start slide, + towards the sheets")
    p.add_argument("--rail", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--hold-rotation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fix-walls", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--temperature", type=float, default=10.0)
    p.add_argument("--dt", type=float, default=2.0, help="fs")
    p.add_argument("--ps", type=float, default=300.0, help="longest run")
    p.add_argument("--equil-ps", type=float, default=6.0, help="Langevin start")
    p.add_argument("--friction", type=float, default=2.0, help="Langevin, 1/ps")
    p.add_argument("--relax-steps", type=int, default=300, help="FIRE steps of the start")
    p.add_argument("--fmax", type=float, default=0.01, help="FIRE, eV/Angstrom")
    p.add_argument("--cut", type=float, default=10.0, help="outcome at |dx| > cut, past barriers")
    p.add_argument("--stop-gap", type=float, default=4.2, help="contact below this distance")
    p.add_argument("--every", type=int, default=48, help="steps between log rows")
    p.add_argument("--frame-every", type=int, default=480)
    p.add_argument("--checkpoint-every", type=int, default=4800)
    return p


def ribbon(chains: int, cells: int) -> np.ndarray:
    """Ribbon of zigzag chains, cells long in x; atoms with fewer than two bonds (2.4 A)
    dropped; y starts at 0."""
    q = np.concatenate(
        [LAYER[2 * (c % 2) : 2 * (c % 2) + 2] + [i * A, (c // 2) * B, 0]
         for c in range(chains) for i in range(cells)]
    )  # fmt: skip
    d = np.linalg.norm(q[:, None] - q[None], axis=-1)
    q = q[((d < 2.4) & (d > 0)).sum(1) >= 2]
    return q - [0, q[:, 1].min(), 0]


def sheet(ny: int, nx: int) -> np.ndarray:
    """Full layer, periodic in y over ny cells, nx cells long in x."""
    return np.concatenate([LAYER + [i * A, j * B, 0] for i in range(nx) for j in range(ny)])


def slot_cell(
    h: float, dx: float = 0.0, shape: tuple[int, ...] = SHAPE, lz: float = 100.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions [N, 3], pieces [N], cell [3, 3]) at sheet gap h and slide dx (Angstrom)."""
    m_chains, m_cells, l_chains, n_slot, n_sheet, ny = shape
    ly, lx = ny * B, (n_slot + n_sheet) * A
    wall, m = ribbon(l_chains, n_slot), ribbon(m_chains, m_cells)
    gap = (ly - np.ptp(wall[:, 1]) - np.ptp(m[:, 1])) / 2
    m = m + [n_slot * A - m_cells * A / 2 + dx, np.ptp(wall[:, 1]) + gap, 0]
    s = sheet(ny, n_sheet) + [n_slot * A, 0, 0]
    x = np.concatenate([m, wall, s + [0, 0, THICK + h], s - [0, 0, THICK + h]])
    x[:, 0] %= lx
    pieces = np.repeat([0, 1, 2, 3], [len(m), len(wall), len(s), len(s)])
    return x, pieces, np.diag([lx, ly, lz])


def distances(x: np.ndarray, pieces: np.ndarray, cell: np.ndarray) -> tuple[float, float]:
    """Smallest M-L and M-sheet distances over the x and y images."""
    m = torch.as_tensor(x[pieces == 0])
    out = []
    for other in (pieces == 1, pieces >= 2):
        q = torch.as_tensor(x[other])
        d = [
            torch.cdist(m, q + torch.tensor([i * cell[0, 0], j * cell[1, 1], 0.0])).min()
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
        ]
        out.append(float(torch.stack(d).min()))
    return out[0], out[1]


def heights(x: np.ndarray, pieces: np.ndarray) -> tuple[float, float]:
    """Gaps between M's upper and the top sheet's lower atom plane, and between the bottom
    sheet's upper and M's lower plane (planes split at each piece's mean z)."""

    def plane(k: int, upper: bool) -> float:
        z = x[pieces == k, 2]
        return float(z[(z > z.mean()) == upper].mean())

    return plane(2, False) - plane(0, True), plane(0, False) - plane(3, True)


class Held(NamedTuple):
    """Constraints: orthonormal directions q [3N, K]; free [N, 1], 0 for fixed atoms, else 1."""

    q: np.ndarray
    free: np.ndarray


def constraints(
    x0: np.ndarray, pieces: np.ndarray, rail: bool, turn: bool, slide: bool, fixed: bool = False
) -> Held:
    """Directions held: centres of mass of L and the sheets; of M in
    y and z if rail, along x unless slide; if turn the Eckart rotations of M and L about their
    centres and of the sheets (periodic in y) about y. fixed: L and the sheets do not
    move at all."""
    n, rows = len(x0), []

    def centre(k: int, a: int) -> np.ndarray:
        r = np.zeros((n, 3))
        r[pieces == k, a] = 1.0
        return r

    for k in (1, 2, 3):
        rows += [centre(k, a) for a in range(3)]
    rows += [centre(0, a) for a in (1, 2)] if rail else []
    rows += [] if slide else [centre(0, 0)]
    for piece, axes in enumerate(((0, 1, 2), (0, 1, 2), (1,), (1,)) if turn else ()):
        m = pieces == piece
        q0 = x0[m] - x0[m].mean(0)
        for k in axes:  # (sum_i q0_i x x_i)_k = eps_kab q0_ia x_ib
            r = np.zeros((n, 3))
            r[m] = np.cross(np.eye(3)[k], q0)
            rows.append(r)
    q, _ = np.linalg.qr(np.stack([r.ravel() for r in rows], 1))
    return Held(q, 1.0 * ((pieces == 0) | (not fixed))[:, None])


def project(f: np.ndarray, held: Held) -> np.ndarray:
    """f [N, 3] less its components along the constraint directions, 0 on fixed atoms."""
    g = (f * held.free).ravel()
    return (g - held.q @ (held.q.T @ g)).reshape(f.shape) * held.free


def restore(x: np.ndarray, held: Held, target: np.ndarray) -> np.ndarray:
    """x moved back onto the constraint surface q^T x = target (rounding only)."""
    g = x.ravel()
    return x - (held.q @ (held.q.T @ g - target)).reshape(x.shape) * held.free


def angles(x: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """Rotation of x against x0 about their centres (Kabsch), as tilt (y), roll (x), yaw (z)
    components of the rotation vector, in degrees."""
    p, p0 = x - x.mean(0), x0 - x0.mean(0)
    u, _, vt = np.linalg.svd(p0.T @ p)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T  # p ~ p0 @ r.T
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
    s = np.linalg.norm(w)
    th = np.arctan2(s, (np.trace(r) - 1) / 2)
    w = w * (th / s if s > 0 else 1.0)
    return np.degrees(w[[1, 0, 2]])


def build_model(args: argparse.Namespace) -> tuple[Dualectic, Dualectic, dict]:
    """(model of the file, the same with omega0 times --strength, Calculator keywords)."""
    base, species = common.load_model(args)
    model = copy.deepcopy(base)
    with torch.no_grad():
        model.omega0.mul_(args.strength)
    return base, model, {"species": species}


def model_terms(model: Dualectic, kw: dict, cell: np.ndarray, padding: float | None) -> Terms:
    """x -> energy and forces of the model for the slab (pair term in free space)."""
    calc = Calculator(model, padding=padding, free_space=True, **kw)
    kept: dict = {}

    def terms(x: np.ndarray) -> tuple[float, np.ndarray]:
        atoms = kept.get(len(x))
        if atoms is None:
            atoms = kept[len(x)] = Atoms(f"P{len(x)}", positions=x, cell=cell, pbc=PBC)
            atoms.calc = calc
        atoms.positions = x
        f = atoms.get_forces()  # energy from the same pass
        return atoms.get_potential_energy(), f

    return terms


def fire(x: np.ndarray, terms: Terms, held: Held, steps: int, fmax: float) -> np.ndarray:
    """FIRE minimisation of terms under constraints (Bitzek et al., PRL 97, 170201 (2006);
    standard parameters, time step 2 fs, unit masses in eV ps^2/A^2 of MASS)."""
    dt, dt_max, a, n_pos = 0.002, 0.01, 0.1, 0
    target = held.q.T @ x.ravel()
    v = np.zeros_like(x)
    f = project(terms(x)[1], held)
    for _ in range(steps):
        if np.linalg.norm(f, axis=1).max() < fmax:
            break
        if (f * v).sum() > 0:
            v = (1 - a) * v + a * f * np.linalg.norm(v) / np.linalg.norm(f)
            n_pos += 1
            if n_pos > 5:
                dt, a = min(dt * 1.1, dt_max), a * 0.99
        else:
            v, dt, a, n_pos = v * 0, dt * 0.5, 0.1, 0
        v = v + dt * f / MASS
        x = restore(x + dt * v, held, target)
        f = project(terms(x)[1], held)
    return x


def thermal_start(
    x0: np.ndarray, terms: Terms, held: Held, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Langevin at --temperature on terms with all centres and rotations held; (x, v, z),
    z three standard normals for M's centre-of-mass velocity."""
    rng = np.random.default_rng(args.seed)
    t, dt, gam = args.temperature, args.dt / 1000, args.friction
    sd = np.sqrt(KB * t / MASS)
    target = held.q.T @ x0.ravel()
    x, v = x0.copy(), project(rng.standard_normal(x0.shape) * sd, held)
    f, c = project(terms(x)[1], held), np.exp(-gam * dt)
    for _ in range(int(round(args.equil_ps / dt))):
        v += 0.5 * dt * f / MASS
        x = restore(x + dt * v, held, target)
        f = project(terms(x)[1], held)
        v += 0.5 * dt * f / MASS
        v = project(v * c + np.sqrt(1 - c * c) * sd * rng.standard_normal(v.shape), held)
    return x, v, rng.standard_normal(3)


def relaxed(
    args: argparse.Namespace, x0: np.ndarray, pieces: np.ndarray, cell: np.ndarray, energy: Terms
) -> tuple[np.ndarray, dict]:
    """(x0 relaxed by energy, the model at strength 1, sheets back at gap --height; info), read
    from or written to OUT/start_<hash>.npz."""
    key = repr((args.height, args.dx, args.shape, args.relax_steps, args.fmax, args.padding,
                args.dtype, "rotations held"))  # fmt: skip
    digest = hashlib.sha256(args.model.read_bytes() + key.encode()).hexdigest()[:16]
    path = args.out / f"start_{digest}.npz"
    if path.exists():
        with np.load(path) as f:
            return f["x"], {"start_file": path.name}
    held = constraints(x0, pieces, True, True, False)
    x = fire(x0, energy, held, args.relax_steps, args.fmax)
    fmax = float(np.linalg.norm(project(energy(x)[1], held), axis=1).max())
    up, down = heights(x, pieces)
    x[pieces == 2, 2] += args.height - up
    x[pieces == 3, 2] -= args.height - down
    info = dict(h_relaxed=(up, down), d_relaxed=distances(x, pieces, cell), fmax_relaxed=fmax)
    common.save(path, lambda f: np.savez(f, x=x))
    return x, {"start_file": path.name, **info}


def start(
    args: argparse.Namespace, x0: np.ndarray, pieces: np.ndarray, cell: np.ndarray, terms: Terms
) -> dict:
    """Relaxation and thermal start on terms (the model at strength 1): the initial state."""
    clock = time.perf_counter()
    x0, info = relaxed(args, x0, pieces, cell, terms)
    held = constraints(x0, pieces, True, True, False, args.fix_walls)
    info["relax_s"], clock = time.perf_counter() - clock, time.perf_counter()
    x, v, z = thermal_start(x0, terms, held, args)
    info["thermal_s"] = time.perf_counter() - clock
    m = pieces == 0
    vcm = z * np.sqrt(KB * args.temperature / (m.sum() * MASS))
    v[m] += vcm if not args.rail else [vcm[0], 0, 0]
    return dict(x=x, v=v, x_ref=x0, step=0, rows=0, frames=0, h0=None, stopped=False, start=info)


def main(argv: list[str] | None = None) -> dict:
    args = parser().parse_args(argv)
    common.setup(args)
    if args.checkpoint_every % args.every:
        raise ValueError("checkpoint_every a multiple of every")
    torch.manual_seed(args.seed)
    x0, pieces, cell = slot_cell(args.height, args.dx, tuple(args.shape))
    base, model, kw = build_model(args)
    whole = model_terms(model, kw, cell, args.padding)
    lr_model = copy.deepcopy(model)
    lr_model.short_range = False
    lr = model_terms(lr_model, kw, cell, args.padding)  # drive on log rows
    variant = f"M{model.n_max}"
    out = args.out / f"{variant}_x{args.strength:g}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log, traj, ckpt = out / "log.csv", out / "traj.traj", out / "checkpoint.pkl"
    n, m = len(pieces), pieces == 0
    if ckpt.exists():
        with open(ckpt, "rb") as fh:
            st = pickle.load(fh)
        common.truncate(log, traj, st["rows"], st["frames"])
    else:
        traj.unlink(missing_ok=True)
        log.unlink(missing_ok=True)
        st = start(args, x0, pieces, cell, model_terms(base, kw, cell, args.padding))
    x_ref = st["x_ref"]
    held = constraints(x_ref, pieces, args.rail, args.hold_rotation, True, args.fix_walls)
    target = held.q.T @ x_ref.ravel()
    x, v, step = st["x"].copy(), st["v"].copy(), st["step"]
    c0 = x_ref[m].mean(0)

    def terms(x: np.ndarray) -> tuple[float, np.ndarray]:
        """Energy and held forces."""
        e, f = whole(x)
        return e, project(f, held)

    e, f = terms(x)
    moving, turns = (m.sum(), 3) if args.fix_walls else (n, 8)
    dof = 3 * moving - (3 if args.fix_walls else 12) - (turns if args.hold_rotation else 0)

    def energy() -> tuple[float, float]:
        kin = 0.5 * MASS * (v * v).sum()
        u = np.concatenate([v[pieces == k] - v[pieces == k].mean(0) for k in range(4)])
        return float(kin + e), float(MASS * (u * u).sum() / (dof * KB))

    if st["h0"] is None:
        st["h0"] = energy()[0]
    dt, steps = args.dt / 1000, int(round(args.ps * 1000 / args.dt))
    steps = -(-steps // args.every) * args.every  # end on a log row, so the end is checkpointed
    clock, start_step = time.perf_counter(), step
    while step < steps and not st["stopped"]:
        v += 0.5 * dt * f / MASS
        x = restore(x + dt * v, held, target)
        e, f = terms(x)
        v += 0.5 * dt * f / MASS
        step += 1
        if step % args.every:
            continue
        h, temp = energy()
        drive = float(lr(x)[1][m, 0].sum())
        d = x[m].mean(0) - c0
        d_ml, d_ms = distances(x, pieces, cell)
        end = -1 if d[0] < -args.cut else (1 if d[0] > args.cut else 0)
        end = 2 if min(d_ml, d_ms) < args.stop_gap else end
        values = (step, step * dt, *d, *angles(x[m], x_ref[m]), d_ml, d_ms, drive * 1e3, temp)
        row = dict(zip(COLUMNS, (*values, h, h - st["h0"], end), strict=True))
        with open(log, "a" if st["rows"] else "w") as fh:
            if not st["rows"]:
                fh.write(",".join(row) + "\n")
            fh.write(",".join(repr(float(r)) for r in row.values()) + "\n")
        st["rows"] += 1
        st["stopped"] = end != 0
        if step % args.frame_every == 0 or st["stopped"]:
            with Trajectory(traj, "a") as t:
                t.write(Atoms(f"P{n}", x, cell=cell, pbc=PBC, tags=pieces))
            st["frames"] += 1
        if step % args.checkpoint_every == 0 or st["stopped"] or step >= steps:
            st.update(x=x.copy(), v=v.copy(), step=step)
            common.save(ckpt, lambda f: pickle.dump(st, f))
    wall, dev = time.perf_counter() - clock, torch.device(args.device)
    rows = common.read_log(out)
    last, info = (rows[-1] if rows else {}), st["start"]
    names = {-1: "slot", 1: "sheets", 2: "contact", 0: "undecided"}
    gpu = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None
    result = {
        "variant": variant,
        "strength": args.strength,
        "seed": args.seed,
        "atoms": n,
        "outcome": names[int(last.get("outcome", 0))],
        "time_ps": last.get("time_ps"),
        "drive_start": rows[0]["drive"] if rows else None,
        "min_d_ml": min((r["d_ml"] for r in rows), default=None),
        "max_abs_e_change_meV_per_atom": max((abs(r["e_change"]) for r in rows), default=0)
        * 1e3
        / n,
        "seconds_per_step": wall / max(step - start_step, 1),
        "device_peak_GB": gpu,
        "start": info,
    }
    common.write_json(out / "summary.json", result)
    print(
        f"{result['outcome']} at {result['time_ps']} ps; {result['seconds_per_step']:.3f} s per "
        f"step, relaxation {info['relax_s']:.0f} s, thermal start {info['thermal_s']:.0f} s"
        + ("" if gpu is None else f", peak GPU memory {gpu:.2f} GB")
    )
    return result


if __name__ == "__main__":
    main()
