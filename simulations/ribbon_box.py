"""Ribbon box: one flexible black phosphorus ribbon per cell picks sheets or stacks by the shape
of its fixed-volume cell.

System. A one-layer ribbon, zigzag along x and infinite there, --width bulk cells across y, in a
diagonal 3D periodic cell. The volume is fixed; only s = ln(Ly/Lz) moves, with mass
Q (Ly0^2 + Lz0^2) / 4, Q = --qmass ribbon masses, and atoms are not scaled with the cell. At
fixed Cartesian positions dE/ds = D/2, D = Ly dE/dLy - Lz dE/dLz: D > 0 drives the ribbon
towards its in-plane image (sheets, edges meet), D < 0 towards its image across the stacking gap
(stacks, faces meet). The run stops when one nearest gap falls below --stop-gap.

Start. The ribbon is relaxed by the model at strength 1 (two periods in 40 Angstrom of vacuum,
tiled); Ly and Lz give it the gaps --dy, --dz, which lie between the gaps at which the fits of
orders 2 and 3 change direction. --start FILE keeps ribbon, box and a hash of the model file, so
that all seeds and strengths of one fit share one start. Langevin at --temperature on the model
at strength 1 follows, then s-dot from Maxwell.

Held fixed. --hold-tilt (default) holds the rigid rotation about x (Eckart condition
sum_i (q0_i x x_i)_x = 0, q0 the start shape about its centre): the two edges lie in different
sublayers, and a free turn would mix the two contacts. Bending and twisting stay free.
--strength scales the order-2 weight of the ring series.

Integrator: velocity Verlet for atoms and s, ACE and rings every step (--dt 2 fs).

Outputs in OUT/M<n>_x<strength>_seed<seed>/: log.csv (gaps dy, dz, Ly, Lz in Angstrom, s, D of
the long- and short-range parts in meV per period, tilt in degrees, internal temperature,
conserved energy and its change in eV, outcome +1 sheets, -1 stacks, 2 both, 0 none), traj.traj,
checkpoint.pkl (the run resumes from it, bit for bit on the CPU) and summary.json.

Geometry: black phosphorus, a = 3.3136, c = 4.3763 Angstrom (A. Brown and S. Rundqvist, Acta
Cryst. 19, 684 (1965); numbers only).

    python -m simulations.ribbon_box --out DIR --model FILE --start DIR/start.npz --seed 0
"""

import argparse
import copy
import hashlib
import os
import pickle
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from ase import Atoms, units
from ase.io import Trajectory
from scipy.optimize import minimize
from torch import Tensor

from dualectic import Dualectic
from dualectic.shortrange.neighbours import NeighbourCache
from simulations import common
from simulations.structures import P_MASS

A, B = 3.3136, 4.3763  # zigzag (x) and armchair (y) lattice constants, Angstrom
LAYER = np.array(  # one layer, Cartesian, Angstrom
    [[2.4852, 1.83754, 0.0], [0.8284, 0.35061, 0.0], [0.8284, 4.02569, 2.1437],
     [2.4852, 2.53876, 2.1437]]
)  # fmt: skip
# start gaps: dy 0.575 of the way from the order-2 to the order-3 boundary (trained fits, rigid)
DY, DZ = 6.63, 9.5
MASS = P_MASS * units._amu / units._e * 1e4  # eV ps^2 / Angstrom^2
KB = units.kB  # eV/K
EXACT = "donot_use_mm_for_euclid_dist"  # cdist without the matrix-product shortcut
Terms = tuple[Tensor, Tensor, Tensor]  # energy, forces [N, 3], (Ly dE/dLy, Lz dE/dLz)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common.add_args(p)
    p.add_argument("--start", type=Path, help="relaxed ribbon and box (.npz), written or read")
    p.add_argument("--fmax", type=float, default=1e-4, help="relaxation, eV/Angstrom")
    p.add_argument("--strength", type=float, default=1.0, help="factor on the order-2 weight")
    p.add_argument("--width", type=int, default=6, help="ribbon width in bulk cells")
    p.add_argument("--periods", type=int, default=160, help="even")
    p.add_argument("--dy", type=float, default=DY, help="start gap to the in-plane image")
    p.add_argument("--dz", type=float, default=DZ, help="start gap across the stacking gap")
    p.add_argument("--temperature", type=float, default=10.0)
    p.add_argument("--qmass", type=float, default=0.4, help="Q in ribbon masses")
    p.add_argument("--dt", type=float, default=2.0, help="fs")
    p.add_argument("--ps", type=float, default=80.0, help="longest run")
    p.add_argument("--equil-ps", type=float, default=8.0, help="Langevin start")
    p.add_argument("--friction", type=float, default=2.0, help="Langevin, 1/ps")
    p.add_argument("--hold-tilt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--stop-gap", type=float, default=5.0, help="ACE acts below 5.5")
    p.add_argument("--every", type=int, default=48, help="steps between log rows")
    p.add_argument("--frame-every", type=int, default=480)
    p.add_argument("--checkpoint-every", type=int, default=4800)
    return p


def ribbon(width: int, periods: int) -> np.ndarray:
    """Positions [24 width periods, 3] of the flat ribbon, lowest atom at z = 0."""
    one = np.concatenate([LAYER + [0, j * B, 0] for j in range(width)])
    return np.concatenate([one + [i * A, 0, 0] for i in range(periods)])


def gaps(x: Tensor, lengths: Tensor) -> Tensor:
    """Nearest distances [dy, dz] from the ribbon to its image at +Ly and at +Lz (x periodic)."""
    out = []
    for axis in (1, 2):
        d = []
        for k in (-1, 0, 1):
            shift = torch.zeros(3, dtype=x.dtype, device=x.device)
            shift[0], shift[axis] = k * lengths[0], lengths[axis]
            d.append(torch.cdist(x, x + shift, compute_mode=EXACT).min())
        out.append(torch.stack(d).min())
    return torch.stack(out)


def start_lengths(x: np.ndarray, lx: float, dy: float, dz: float) -> tuple[float, float]:
    """(Ly, Lz) that give the flat ribbon the gaps dy and dz, by bisection."""
    t = torch.as_tensor(x)

    def solve(axis: int, target: float) -> float:
        lo, hi = 0.0, 200.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lengths = torch.tensor([lx, 400.0, 400.0], dtype=torch.float64)
            lengths[axis] = mid
            lo, hi = (mid, hi) if gaps(t, lengths)[axis - 1] < target else (lo, mid)
        return (lo + hi) / 2

    return solve(1, dy), solve(2, dz)


def lengths_of(s: float, lx: float, area: float) -> tuple[float, float, float]:
    """Cell lengths at s = ln(Ly/Lz) and Ly Lz = area."""
    return lx, float(np.sqrt(area) * np.exp(s / 2)), float(np.sqrt(area) * np.exp(-s / 2))


def file_hash(path: Path) -> str:
    """First 16 hex digits of the SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def tilt(x: Tensor) -> float:
    """Angle (degrees) of the ribbon's width axis in the yz plane, 0 along y."""
    u = x[:, 1:] - x[:, 1:].mean(0)
    c = u.T @ u
    return float(torch.rad2deg(0.5 * torch.atan2(2 * c[0, 1], c[0, 0] - c[1, 1])))


def build_model(args: argparse.Namespace) -> tuple[Dualectic, Dualectic, dict]:
    """(model of the file, the same with the order-2 weight times --strength, inputs of
    Dualectic.energy), on the device."""
    base, species = common.load_model(args)
    model = copy.deepcopy(base)
    with torch.no_grad():
        model.series[0].mul_(args.strength)
    return base, model, {"species": torch.full((1,), species.index("P"), device=args.device)}


def model_terms(
    model: Dualectic, inputs: dict, dtype: torch.dtype = torch.float64
) -> Callable[[Tensor, Tensor], Terms]:
    """(x, lengths) -> energy, forces and L_a dE/dL_a (a = y, z) at fixed Cartesian x, from
    the stress: L_a dE/dL_a = V sigma_aa + sum_i F_ia x_ia. ACE edges of the short-range part
    from a list cached until terms.reset()."""
    use = model.ace is not None and model.short_range
    cache = [NeighbourCache(model.ace.cutoff, 1.0) if use else None]

    def terms(x: Tensor, lengths: Tensor) -> Terms:
        n = len(x)
        kw = {k: v.expand(n) for k, v in inputs.items()}
        y, cell = x.to(dtype), torch.diag(lengths).to(dtype)
        edges = cache[0](y, cell) if use else None
        e, f, stress = model(y, cell, edges=edges, **kw)
        ldl = lengths.prod() * stress.diagonal().double() + (f.double() * x).sum(0)
        return e.double(), f.double(), ldl[1:]

    def reset() -> None:
        cache[0] = NeighbourCache(model.ace.cutoff, 1.0) if use else None

    terms.reset = reset  # type: ignore[attr-defined]
    return terms


def relaxed_start(
    terms: Callable[[Tensor, Tensor], Terms], args: argparse.Namespace
) -> tuple[np.ndarray, float, float, float, float]:
    """(ribbon [N, 3] of --periods, Ly, Lz, dy, dz): the ribbon relaxed by terms (two periods,
    40 Angstrom of vacuum, L-BFGS to --fmax) in the box of the gaps --dy, --dz; from or to
    --start, which must belong to the same model file."""
    if args.start is not None and args.start.exists():
        d, tag = np.load(args.start), file_hash(args.model)
        got = str(d["model"]) if "model" in d.files else "unknown"
        if int(d["width"]) != args.width or got != tag:
            raise ValueError(f"{args.start}: width {int(d['width'])}, model {got}; run: {tag}")
        x2, (ly, lz, dy, dz) = d["x"], d["box"]
    else:
        x2 = ribbon(args.width, 2)
        ln = torch.tensor([2 * A, args.width * B + 40, 40.0], dtype=torch.float64)
        ln = ln.to(args.device)

        def fun(flat: np.ndarray) -> tuple[float, np.ndarray]:
            x = torch.as_tensor(flat.reshape(-1, 3), device=args.device)
            e, f, _ = terms(x, ln)
            return float(e), -f.cpu().numpy().ravel()

        opt = {"gtol": args.fmax, "maxiter": 5000}
        res = minimize(fun, x2.ravel(), jac=True, method="L-BFGS-B", options=opt)
        x2 = res.x.reshape(-1, 3)
        x2 = x2 - x2.min(0) * [0, 1, 1]
        (ly, lz), dy, dz = start_lengths(x2, 2 * A, args.dy, args.dz), args.dy, args.dz
        if args.start is not None:
            tmp = args.start.with_suffix(f".tmp{os.getpid()}.npz")
            np.savez(tmp, x=x2, box=[ly, lz, dy, dz], width=args.width, model=file_hash(args.model))
            os.replace(tmp, args.start)
    x = np.concatenate([x2 + [i * 2 * A, 0, 0] for i in range(args.periods // 2)])
    return x, float(ly), float(lz), float(dy), float(dz)


def turn(x0: Tensor) -> Tensor:
    """Unit direction [N, 3] of the rigid rotation about x of x0 about its centre (Eckart)."""
    q = x0 - x0.mean(0)
    r = torch.stack([torch.zeros_like(q[:, 0]), -q[:, 2], q[:, 1]], 1)
    return r / r.norm()


def still(x: np.ndarray, v: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """No net momentum, no rotation about x; centre and orientation in yz back to x0."""
    c, c0 = x.mean(0), x0.mean(0)
    v = v - v.mean(0)
    y, z = (x - c)[:, 1], (x - c)[:, 2]
    om = (y * v[:, 2] - z * v[:, 1]).sum() / (y**2 + z**2).sum()
    v[:, 1] += om * z
    v[:, 2] -= om * y
    y0, z0 = (x0 - c0)[:, 1], (x0 - c0)[:, 2]
    th = np.arctan2((y0 * z - z0 * y).sum(), (y0 * y + z0 * z).sum())
    rot = np.array([[1, 0, 0], [0, np.cos(th), np.sin(th)], [0, -np.sin(th), np.cos(th)]])
    return c0 + (x - c) @ rot.T, v @ rot.T


def thermal_start(
    x0: np.ndarray, lengths: np.ndarray, terms: Callable, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, float]:
    """Langevin at --temperature on terms in the box of lengths; (x, v, z), z a standard normal
    for s-dot."""
    rng = np.random.default_rng(args.seed)
    t, dt, gam = args.temperature, args.dt / 1000, args.friction
    sd = np.sqrt(KB * t / MASS)
    x, v = x0.copy(), rng.standard_normal(x0.shape) * sd
    dev = torch.device(args.device)
    ln = torch.as_tensor(lengths, device=dev)

    def force(x: np.ndarray) -> np.ndarray:
        return terms(torch.as_tensor(x, device=dev), ln)[1].cpu().numpy()

    f, c = force(x), np.exp(-gam * dt)
    for step in range(int(round(args.equil_ps / dt))):
        v += 0.5 * dt * f / MASS
        x += dt * v
        f = force(x)
        v += 0.5 * dt * f / MASS
        v = v * c + np.sqrt(1 - c * c) * sd * rng.standard_normal(v.shape)
        if step % 10 == 0:
            x, v = still(x, v, x0)
    x, v = still(x, v, x0)
    return x, v, float(rng.standard_normal())


def outcome(g: Tensor, stop: float) -> int:
    """+1 sheets (dy below stop), -1 stacks (dz), 2 both, 0 none."""
    dy, dz = (bool(v < stop) for v in g)
    return 2 if dy and dz else (1 if dy else (-1 if dz else 0))


def main(argv: list[str] | None = None) -> dict:
    args = parser().parse_args(argv)
    common.setup(args)
    if args.periods % 2 or args.checkpoint_every % args.every:
        raise ValueError("periods even, checkpoint_every a multiple of every")
    torch.manual_seed(args.seed)
    dev, f64 = torch.device(args.device), torch.float64
    base, model, inputs = build_model(args)
    variant = f"M{model.n_max}"
    out = args.out / f"{variant}_x{args.strength:g}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log, traj, ckpt = out / "log.csv", out / "traj.traj", out / "checkpoint.pkl"

    t0, dtype, lx = time.perf_counter(), common.DTYPES[args.dtype], args.periods * A
    lr_model = copy.deepcopy(model)
    lr_model.short_range = False
    lr = model_terms(lr_model, inputs, dtype)  # long-range part alone: log rows only
    whole = model_terms(base, inputs, dtype)  # strength 1: relaxation and thermal start
    x0, ly0, lz0, dy0, dz0 = relaxed_start(whole, args)
    n, l0 = len(x0), np.array([lx, ly0, lz0])
    run_terms = model_terms(model, inputs, dtype)
    x0t = torch.as_tensor(x0, device=dev)

    axis, dof = turn(x0t) if args.hold_tilt else 0 * x0t, 3 * n - 3 - args.hold_tilt

    def held(f: Tensor) -> Tensor:
        return f - axis * (axis * f).sum()

    def terms(x: Tensor, lengths: Tensor) -> Terms:
        e, f, ldl = run_terms(x, lengths)
        return e, held(f), ldl

    if ckpt.exists():
        with open(ckpt, "rb") as fh:
            st = pickle.load(fh)
        common.truncate(log, traj, st["rows"], st["frames"])
    else:
        traj.unlink(missing_ok=True)
        log.unlink(missing_ok=True)
        x, v, z = thermal_start(x0, l0, whole, args)
        ms = args.qmass * n * MASS * (ly0**2 + lz0**2) / 4
        sdot = z * float(np.sqrt(KB * args.temperature / ms))
        st = dict(x=x, v=v, s=float(np.log(ly0 / lz0)), sdot=sdot, ms=ms, step=0, rows=0)
        st.update(frames=0, h0=None, stopped=False, first={}, start=(ly0, lz0))
        st["setup_s"] = time.perf_counter() - t0
    x, v = (torch.as_tensor(st[k], device=dev) for k in ("x", "v"))
    v = held(v) if st["step"] == 0 else v
    s, sdot, ms, step, (ly0, lz0) = st["s"], st["sdot"], st["ms"], st["step"], st["start"]
    area = ly0 * lz0

    def lengths(s: float) -> Tensor:
        return torch.tensor(lengths_of(s, lx, area), dtype=f64, device=dev)

    ln = lengths(s)
    e, f, d = terms(x, ln)

    def energy() -> tuple[float, float]:
        u = v - v.mean(0)
        kin = 0.5 * MASS * (v * v).sum() + 0.5 * ms * sdot**2
        return float(kin + e), float(MASS * (u * u).sum() / (dof * KB))

    if st["h0"] is None:
        st["h0"] = energy()[0]
    dt, steps = args.dt / 1000, int(round(args.ps * 1000 / args.dt))
    clock, start_step = time.perf_counter(), step
    while step < steps and not st["stopped"]:
        v += 0.5 * dt * f / MASS
        sdot -= 0.5 * dt * float(d[0] - d[1]) / 2 / ms
        x = x + dt * v
        s += dt * sdot
        ln = lengths(s)
        e, f, d = terms(x, ln)
        v += 0.5 * dt * f / MASS
        sdot -= 0.5 * dt * float(d[0] - d[1]) / 2 / ms
        step += 1
        if step % args.every:
            continue
        g = gaps(x, ln)
        h, temp = energy()
        end = outcome(g, args.stop_gap)
        lr.reset()  # a fresh list, so that resumed and whole runs agree
        dl = lr(x, ln)[2]
        d_long = float(dl[0] - dl[1]) / args.periods * 1e3
        d_short = float(d[0] - d[1]) / args.periods * 1e3 - d_long
        row = dict(step=step, time_ps=step * dt, dy=float(g[0]), dz=float(g[1]), Ly=float(ln[1]))
        row.update(Lz=float(ln[2]), s=s, D_long=d_long, D_short=d_short, tilt=tilt(x))
        row.update(temperature=temp, e_tot=h, e_change=h - st["h0"], outcome=end)
        with open(log, "a" if st["rows"] else "w") as fh:
            if not st["rows"]:
                fh.write(",".join(row) + "\n")
            fh.write(",".join(repr(float(r)) for r in row.values()) + "\n")
        st["rows"] += 1
        for key, val in (("dy<5.5", row["dy"] < 5.5), ("dz<5.5", row["dz"] < 5.5)):
            if val and key not in st["first"]:
                st["first"][key] = row["time_ps"]
        st["stopped"] = end != 0
        if step % args.frame_every == 0 or st["stopped"]:
            with Trajectory(traj, "a") as t:
                t.write(Atoms(f"P{n}", x.cpu().numpy(), cell=ln.cpu().numpy(), pbc=True))
            st["frames"] += 1
        if step % args.checkpoint_every == 0 or st["stopped"] or step >= steps:
            st.update(x=x.cpu().numpy(), v=v.cpu().numpy(), s=s, sdot=sdot, step=step)
            common.save(ckpt, lambda fh: pickle.dump(st, fh))
            run_terms.reset()  # a fresh list, as on resume
            e, f, d = terms(x, ln)
    wall, cuda = time.perf_counter() - clock, dev.type == "cuda"
    rows = common.read_log(out)
    last = rows[-1] if rows else {}
    names = {1: "sheets", -1: "stacks", 2: "both", 0: "undecided"}
    de = max((abs(r["e_change"]) for r in rows), default=0) / n * 1e3
    result = dict(variant=variant, strength=args.strength, seed=args.seed, atoms=n)
    result.update(outcome=names[int(last.get("outcome", 0))], time_ps=last.get("time_ps"))
    result.update(first_ps=st["first"], D_long_start=rows[0]["D_long"] if rows else None)
    sps = wall / max(step - start_step, 1)
    gb = torch.cuda.max_memory_allocated(dev) / 1e9 if cuda else None
    result.update(max_abs_e_change_meV_per_atom=de, seconds_per_step=sps, device_peak_GB=gb)
    result.update(setup_s=st.get("setup_s", 0.0), start=dict(Ly=ly0, Lz=lz0, dy=dy0, dz=dz0, Ms=ms))
    common.write_json(out / "summary.json", result)
    gpu = f", peak GPU memory {gb:.2f} GB" if cuda else ""
    print(f"{result['outcome']} at {result['time_ps']} ps; {sps:.3f} s per step, ", end="")
    print(f"{result['setup_s']:.0f} s relaxation and thermal start{gpu}")
    return result


if __name__ == "__main__":
    main()
