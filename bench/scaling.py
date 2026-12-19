"""Errors and cost of the series truncated at n = 4 on supercells of the cells of bench.cells,
against pseudo-MBD of the same supercell (Section sec:results).

Sizes: the unit cell repeated m x m x m, m in SIZES; model n_max 4, rank RANK, l_max in L_MAX,
float64. Reference of size m: pseudo-MBD of the supercell as a general periodic cell on the
shifted grid(m)^3 = max(1, G / m)^3 k-grid, the k density of the unit cell on G^3; its cost is
one step of energy and forces, as for the model. The unit cell is also run on the grids
CONVERGENCE. Tiled reference: the unit cell on the grid (m grid(m))^3 repeated m^3 times, the
same quantity; it stands in where the direct reference did not finish. Timing points: the
reference step alone on the supercells SHAPES, m_i copies along cell row i on the grid g / m_i
per row, for the k density g = G (the sizes between and beyond the cubic ones) and the coarser
ones g in COARSE; the error of a coarser density is that of the unit cell on the grid g against
the grid G.

Each point runs in its own process within a time budget; a failure is recorded and the larger
sizes of its series are skipped. The file is written after every point; a rerun skips recorded
points (except predicted or skipped ones, and those over a smaller budget or memory) and refuses
records of other parameters; --again runs the model points again and keeps the references.
Reference arrays are cached in CACHE.

    python -m bench.scaling OUT.json --system water|nanotube [--device cpu|cuda] [--max-m M]
        [--max-atoms N] [--l-max 4 5 ...] [--budget-model S] [--budget-reference S] [--again]
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from bench import cells
from bench.pseudo_mbd import (
    F64,
    N_MAX,
    cache_key,
    k_points,
    load_reference,
    max_rss,
    reference_point,
    tensors,
)
from bench.timing import environment, one_thread, timed
from dualectic.decomposition.basis import RadialBasis
from dualectic.model import ETA, OMEGA0, Dualectic

G = 16  # k-points per axis of the unit cell's reference
SIZES = (1, 2, 4, 8, 16)
L_MAX = (4, 5, 6, 7, 8)
RANK = 16
CONVERGENCE = (1, 2, 4, 8, 12, G)  # unit-cell grids
COARSE = (8, 4, 2)  # coarser k densities of the timing points, as grids of the unit cell
BUDGET = {  # seconds per point process
    "cpu": {"model": 1800.0, "reference": 14400.0},
    "cuda": {"model": 900.0, "reference": 3600.0},
}
# Supercells of the timing points; a cubic one is timed only where it has no reference.
SHAPES = ((1, 1, 1), (1, 1, 2), (1, 2, 2), (2, 2, 2), (2, 2, 4), (2, 4, 4), (4, 4, 4))
# Bytes per element of a 3N x 3N matrix at the peak of a reference with its rings, whose
# gradients go through the whole matrix.
BYTES_PER_ELEMENT = {"real": 256, "complex": 512}
# The same for the step alone: five matrices (four at the diagonalisation, 64 B per complex
# element on a CPU at N = 768, and a margin).
STEP_BYTES = {"real": 40, "complex": 80}
FEW = 30.0  # a point predicted above this many seconds per step is timed once
CACHE = Path(os.environ.get("DUALECTIC_BENCH_CACHE", "~/.cache/dualectic/bench")).expanduser()
CACHE = CACHE / "scaling"
_ROOT = Path(__file__).resolve().parent.parent
_OOM = ("out of memory", "outofmemoryerror", "can't allocate memory")

LEGEND = {
    "kind": "reference: pseudo-MBD of the supercell on its grid; model: one setting at one size; "
    "timing: the step of the reference alone, m and grid per cell row",
    "m": "copies of the unit cell along each cell row; n_atoms = m^3 times the unit cell's",
    "grid": "points per axis of the shifted k-grid of the reference: max(1, G / m), G = 16",
    "unit_grid": "m grid: the grid of the unit cell with the same k density (timing: g)",
    "status": "ok; over budget; over memory; failed (an error); killed (by a signal); skipped (a "
    "smaller size did not finish, or no reference)",
    "predicted": "true: the status was predicted from a smaller size, the point was not run; "
    "predicted_seconds or predicted_bytes",
    "budget": "seconds allowed to the point's process; memory: bytes of the device",
    "seconds": "wall time of one step, minimum over the timed calls after the warm-up calls: "
    "energy and forces, for the model and for the reference",
    "median": "seconds, median of the timed calls",
    "wall": "seconds, the whole process of the point",
    "peak_memory": "bytes allocated on the GPU at the peak of the timed calls (null on the CPU)",
    "max_rss": "bytes, peak resident set of the process after the timed calls",
    "energy": "eV per supercell; energy_mev_per_atom in meV",
    "rings": "eV per supercell: E^(n)_ref, n = 2..4; model.rings: E^(n) of the model",
    "rings_error": "status of the rings of a reference whose energy-and-forces step finished",
    "rms_force": "eV/Angstrom, RMS over the 3N components of the reference forces",
    "spectral_interval": "[min, max] eigenvalue of A^(1/2) T A^(1/2) at omega = 0 over the grid",
    "convergence": "unit cell, between successive grids: relative change of energy and rings, "
    "energy change in meV per atom, RMS force change over rms_force of the finer grid; "
    "error: the same of each coarser grid against the finest",
    "against_tiled": "direct against tiled reference: |E / E_tiled - 1| per order, and "
    "RMS(F - F_tiled) / rms_force",
    "reference": "of a model record: the reference used, direct or tiled (tile^3 copies)",
    "errors": "energy errors in percent of |E_ref| (orders: of |E^(n)_ref|) and meV per atom; "
    "forces RMS in percent of rms_force; truncation T, decomposition D, E - E_ref = T + D",
}


def parameters() -> dict:
    """The physical parameters, as recorded in each record."""
    return {"eta_per_angstrom": ETA, "omega0_ev": OMEGA0, "alpha_bohr3": dict(cells.POLARISABILITY)}


def grid_of(m: int, g: int | None = None) -> int:
    """k-points per axis of the reference of size m at the k density g (G if None)."""
    return max(1, (g or G) // m)


def errors(energy: float, forces: np.ndarray, orders: np.ndarray, ref: dict) -> dict:
    """Errors of the model energy (eV), forces [N, 3] and terms E^(n) [n_max - 1] against ref
    (load_reference): E - E_ref = T + D (Eq. eq:error_split) and the force errors (LEGEND)."""
    n, n_max = len(forces), len(orders) + 1
    e_ref, rings = float(ref["energy"]), ref["rings"][: n_max - 1]
    trunc = rings.sum()
    f_trunc = ref["ring_forces"][: n_max - 1].sum(0)
    rms_ref = np.sqrt((ref["forces"] ** 2).mean())

    def rms(f: np.ndarray) -> float:
        return float(100 * np.sqrt((f * f).mean()) / rms_ref)

    def energy_error(e: float, against: float, scale: float = abs(e_ref)) -> dict:
        return {
            "percent": float(100 * (e - against) / scale),
            "mev_per_atom": float(1e3 * (e - against) / n),
        }

    return {
        "energy": energy_error(energy, e_ref),
        "truncation": energy_error(trunc, e_ref),
        "decomposition": energy_error(energy, trunc),
        "orders": {
            k: energy_error(orders[i], rings[i], abs(rings[i]))
            for i, k in enumerate(range(2, n_max + 1))
        },
        "forces": rms(forces - ref["forces"]),
        "forces_truncation": rms(f_trunc - ref["forces"]),
        "forces_decomposition": rms(forces - f_trunc),
    }


def model_point(spec: dict) -> dict:
    """The model of spec["setting"] on the supercell: seconds per step of energy and forces, peak
    memory, and from the same evaluation the errors against the reference of spec."""
    device = torch.device(spec["device"])
    x, cell, alpha = tensors(spec["system"], spec["m"], device)
    s = spec["setting"]
    model = Dualectic(RadialBasis(l_max=s["l_max"]), s["n_max"], s["rank"])
    model = model.to(device=device, dtype=F64)
    out = {}

    def step() -> None:
        z = x.detach().requires_grad_()
        e = model.energy(z, cell, alpha=alpha, fused=model.fused)
        out["energy"], out["grad"] = e.detach(), torch.autograd.grad(e, z)[0]

    t = timed(step, spec["repeats"], spec["warmup"], device)
    rss = max_rss()
    energy, forces = out["energy"].item(), -out["grad"].cpu().numpy()
    series = model.series
    taylor = series.detach().clone()
    orders = []
    for i in range(len(taylor)):  # E^(n): the series weights set to one order at a time
        with torch.no_grad():
            series.copy_(torch.eye(len(taylor), dtype=F64, device=device)[i] * taylor)
            orders.append(model.energy(x, cell, alpha=alpha, fused=model.fused).item())
    with torch.no_grad():
        series.copy_(taylor)
    ref_spec = spec["reference"]
    ref = load_reference(Path(spec["cache"]), ref_spec["key"], ref_spec["tile"])
    return {
        "seconds": t["min"],
        "median": t["median"],
        "peak_memory": t["peak_memory"],
        "max_rss": rss,
        "model": {"energy": energy, "rings": orders},
        "reference": ref_spec
        | {
            "energy": float(ref["energy"]),
            "rings": ref["rings"].tolist(),
            "rms_force": float(np.sqrt((ref["forces"] ** 2).mean())),
        },
        "errors": errors(energy, forces, np.array(orders), ref),
        "environment": environment(device),
    }


def _text(out: str | bytes | None) -> str:
    return out.decode(errors="replace") if isinstance(out, bytes) else out or ""


def _partial(stdout: str) -> dict | None:
    """The last JSON line of a point's output, if any."""
    for line in reversed(stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def last_line(text: str) -> str:
    """The first sentence of the last line of text; only the part before its first colon if it
    holds a "/" (no file paths in the records)."""
    lines = text.strip().splitlines()
    line = lines[-1].split(". ")[0].strip() if lines else ""
    return line.split(":")[0] if "/" in line else line


def run_point(spec: dict, budget: float) -> dict:
    """The point of spec in a new process limited to budget seconds: its result with the wall
    time, or {"status", "error"}. A reference whose cost line came out keeps its cost, with the
    failure of its rings under "rings_error"."""
    cmd = [sys.executable, "-m", "bench.scaling", "--point", json.dumps(spec)]
    start = time.perf_counter()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=budget)
        code, stdout, stderr = done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as e:
        code, stdout, stderr = None, _text(e.stdout), _text(e.stderr)
    wall = time.perf_counter() - start
    last = _partial(stdout)
    if code == 0 and last is not None:
        return {"status": "ok", "wall": wall, **last}
    if code is None:
        failure = {"status": "over budget", "error": f"stopped after {budget:.0f} s"}
    else:
        oom = any(w in stderr.lower() for w in _OOM)
        status = "over memory" if oom else "killed" if code < 0 else "failed"
        failure = {"status": status, "error": f"exit {code}: {last_line(stderr)}"}
    if spec["kind"] == "reference" and last is not None:
        return {"status": "ok", "wall": wall, **last, "rings_error": failure}
    return failure


def memory_limit(device: str) -> int:
    """Bytes of the GPU (read in a child process, so that this one holds no CUDA context), or of
    the host's physical memory."""
    if device == "cuda":
        code = "import torch; print(torch.cuda.get_device_properties(0).total_memory)"
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        return int(done.stdout.strip())
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _compare(cache: Path, direct: dict, tiled: dict, m: int) -> dict:
    """against_tiled of a direct reference record (LEGEND)."""
    a, b = load_reference(cache, direct["key"]), load_reference(cache, tiled["key"], m)
    rms = np.sqrt((a["forces"] ** 2).mean())
    return {
        "unit_grid": tiled["grid"],
        "energy": float(abs(a["energy"] / b["energy"] - 1)),
        "rings": np.abs(a["rings"] / b["rings"] - 1).tolist(),
        "forces": float(np.sqrt(((a["forces"] - b["forces"]) ** 2).mean()) / rms),
    }


def _convergence(cache: Path, refs: list[dict]) -> dict:
    """convergence of the unit cell from its records on successive grids (LEGEND)."""
    arrays = [load_reference(cache, r["key"]) for r in refs]
    pairs = list(zip(arrays, arrays[1:], strict=False))
    n, fine = refs[0]["n_atoms"], arrays[-1]
    rms = np.sqrt((fine["forces"] ** 2).mean())
    coarse = arrays[:-1]
    error = {
        "energy": [float(abs(a["energy"] / fine["energy"] - 1)) for a in coarse],
        "energy_mev_per_atom": [float(1e3 * abs(a["energy"] - fine["energy"]) / n) for a in coarse],
        "forces": [
            float(np.sqrt(((a["forces"] - fine["forces"]) ** 2).mean()) / rms) for a in coarse
        ],
    }
    return {
        "error": error,
        "grids": [r["grid"] for r in refs],
        "energy": [float(abs(b["energy"] / a["energy"] - 1)) for a, b in pairs],
        "energy_mev_per_atom": [float(1e3 * abs(b["energy"] - a["energy"]) / n) for a, b in pairs],
        "rings": [np.abs(b["rings"] / a["rings"] - 1).tolist() for a, b in pairs],
        "forces": [
            float(np.sqrt(((b["forces"] - a["forces"]) ** 2).mean() / (b["forces"] ** 2).mean()))
            for a, b in pairs
        ],
    }


def document(records: list[dict], system: str) -> dict:
    """The JSON of a record file: LEGEND, the SHA-256 (16 hex digits) of the sources, and the
    records."""
    files = [*_ROOT.glob("src/dualectic/**/*.py")]
    files += [*_ROOT.glob("bench/*.py"), _ROOT / "bench" / "data" / "water64.txt"]
    sources = {
        str(p.relative_to(_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for p in sorted(files)
    }
    return {"legend": LEGEND, "system": system, "sources": sources, "records": records}


def write(path: Path, doc: dict) -> None:
    """Write the JSON document, replacing the file only once it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, path)


def _final(old: dict | None, budget: float, memory: int) -> bool:
    """Whether a recorded point stands: not predicted, not skipped, and not over a smaller budget
    or memory than now."""
    if old is None or old.get("predicted") or old["status"] == "skipped":
        return False
    if old["status"] == "over budget" and old.get("budget", math.inf) < budget:
        return False
    return not (old["status"] == "over memory" and old.get("memory", math.inf) < memory)


def collect(
    path: Path,
    system: str,
    device: str = "cpu",
    sizes: Sequence[int] = SIZES,
    l_maxes: Sequence[int] = L_MAX,
    budget: dict[str, float] | None = None,
    memory: int | None = None,
    runner: Callable[[dict, float], dict] = run_point,
    cache: Path = CACHE,
    again: bool = False,
) -> list[dict]:
    """The reference and model points of system on device, sizes ascending, written to path
    after each point (module docstring); again drops the recorded model points of system first.
    Returns the records."""
    budget = budget or BUDGET[device]
    memory = memory or memory_limit(device)
    records = json.loads(path.read_text())["records"] if path.exists() else []
    now = parameters()
    if any(r.get("parameters") != now for r in records if r["system"] == system):
        raise ValueError(f"{path.name}: records of other parameters than {now}; use a new file")
    if again:
        records = [r for r in records if (r["kind"], r["system"]) != ("model", system)]
    unit = len(cells.unit_cell(system))

    def mine(kind: str) -> list[dict]:
        return [r for r in records if r["kind"] == kind and r["system"] == system]

    def add(r: dict, old: dict | None = None) -> dict:
        if old is None:
            records.append(r)
        else:
            records[records.index(old)] = r
        label = f"l{r['setting']['l_max']}" if r["kind"] == "model" else f"grid {r['grid']}"
        line = f"{system:<9}{r['kind']:<10}{r['n_atoms']:>8} {label:<8} {r['status']:<12}"
        print(line + str(r.get("seconds", "")), flush=True)
        write(path, document(records, system))
        return r

    def usable(r: dict) -> bool:
        return r["status"] == "ok" and "rings_error" not in r

    def reference_of(m: int, grid: int) -> dict:
        old = next((r for r in mine("reference") if (r["m"], r["grid"]) == (m, grid)), None)
        key = cache_key(system, m, grid)
        stands = old is not None and (not usable(old) or (cache / f"{key}.npz").exists())
        if stands and (old["status"] == "ok" or _final(old, budget["reference"], memory)):
            return old
        n = unit * m**3
        base = {"kind": "reference", "system": system, "m": m, "n_atoms": n, "grid": grid}
        base |= {"unit_grid": m * grid, "device": device, "key": key, "parameters": now}
        base |= {"budget": budget["reference"], "memory": memory}
        ok = [r for r in mine("reference") if r["status"] == "ok"]
        last = max(ok, key=lambda r: (r["n_atoms"], r["k_points"]), default=None)
        scale = (n / last["n_atoms"]) ** 3 * k_points(grid) / last["k_points"] if last else 0.0
        smaller = [r for r in mine("reference") if r["grid"] == grid_of(r["m"]) and r["m"] < m]
        need = (3 * n) ** 2 * BYTES_PER_ELEMENT["real" if grid == 1 else "complex"]
        if m > 1 and grid == grid_of(m) and any(r["status"] != "ok" for r in smaller):
            result = {"status": "skipped", "error": "a smaller size did not finish"}
        elif need > memory:
            result = {"status": "over memory", "error": f"predicted {need:.3g} B of {memory:.3g}"}
            result |= {"predicted": True, "predicted_bytes": need}
        elif last is not None and last["wall"] * scale > budget["reference"]:
            guess = last["wall"] * scale
            result = {"status": "over budget", "error": f"predicted {guess:.3g} s"}
            result |= {"predicted": True, "predicted_seconds": guess}
        else:
            few = last is not None and last["seconds"] * scale > FEW
            spec = base | {"warmup": int(not few), "repeats": 1}
            result = runner(spec | {"cache": str(cache)}, budget["reference"])
            result |= {"warmup": spec["warmup"], "repeats": 1}
        return add({**base, **result}, old)

    def timing_of(shape: tuple[int, ...], g: int) -> dict | None:
        """The timing point of shape at the k density g, unless the cubic reference of that
        size and density has a time."""
        n, grid = unit * math.prod(shape), [grid_of(m, g) for m in shape]
        cubic = len(set(shape)) == 1 and any(
            r["status"] == "ok" and (r["m"], r["grid"]) == (shape[0], grid[0])
            for r in mine("reference")
        )
        same = (r for r in mine("timing") if (tuple(r["m"]), r["unit_grid"]) == (shape, g))
        old = next(same, None)
        if cubic or (old and (old["status"] == "ok" or _final(old, budget["reference"], memory))):
            return old
        base = {"kind": "timing", "system": system, "m": list(shape), "n_atoms": n, "grid": grid}
        base |= {"unit_grid": g, "device": device, "parameters": now}
        base |= {"budget": budget["reference"], "memory": memory}
        ok = [r for r in mine("reference") + mine("timing") if r["status"] == "ok"]
        ok = [r for r in ok if r["n_atoms"] <= n]
        last = max(ok, key=lambda r: (r["n_atoms"], r["k_points"]), default=None)
        points = k_points(grid)
        guess = (
            last["seconds"] * (n / last["n_atoms"]) ** 3 * points / last["k_points"] if last else 0
        )
        need = (3 * n) ** 2 * STEP_BYTES["real" if max(grid) == 1 else "complex"]
        warmup = int(guess <= FEW)
        if need > memory:
            result = {"status": "over memory", "error": f"predicted {need:.3g} B of {memory:.3g}"}
            result |= {"predicted": True, "predicted_bytes": need}
        elif guess * (1 + warmup) > budget["reference"]:
            result = {"status": "over budget", "error": f"predicted {guess:.3g} s"}
            result |= {"predicted": True, "predicted_seconds": guess}
        else:
            spec = base | {"warmup": warmup, "repeats": 1}
            result = runner(spec, budget["reference"]) | {"warmup": warmup, "repeats": 1}
        return add({**base, **result}, old)

    units = [reference_of(1, g) for g in CONVERGENCE]
    first = units[-1]
    if all(usable(r) for r in units) and "convergence" not in first:
        first["convergence"] = _convergence(cache, units)
        write(path, document(records, system))
    for m in sizes:
        n = unit * m**3
        direct = reference_of(m, grid_of(m))
        tiled = reference_of(1, m * grid_of(m)) if m > 1 else direct
        if m > 1 and usable(direct) and usable(tiled) and "against_tiled" not in direct:
            direct["against_tiled"] = _compare(cache, direct, tiled, m)
            write(path, document(records, system))
        use, tile = (direct, 1) if usable(direct) else (tiled, m)
        for l_max in l_maxes:
            setting = {"n_max": N_MAX, "l_max": l_max, "rank": RANK, "dtype": "float64"}
            series = [r for r in mine("model") if r["setting"]["l_max"] == l_max]
            old = next((r for r in series if r["m"] == m), None)
            if old is not None and _final(old, budget["model"], memory):
                continue
            base = {"kind": "model", "system": system, "m": m, "n_atoms": n, "setting": setting}
            base |= {"device": device, "periodic": [True] * 3, "parameters": now}
            base |= {"budget": budget["model"]}
            ok = [r for r in series if r["status"] == "ok" and r["m"] < m]
            guess = ok[-1]["seconds"] * n / ok[-1]["n_atoms"] if ok else 0.0
            repeats = 1 if guess > FEW else 3
            if not usable(use):
                result = {"status": "skipped", "error": "no reference of this size"}
            elif len(ok) < len([r for r in series if r["m"] < m]):
                result = {"status": "skipped", "error": "a smaller size did not finish"}
            elif guess * (1 + repeats + N_MAX - 1) > budget["model"]:
                result = {"status": "over budget", "error": f"predicted {guess:.3g} s per step"}
                result |= {"predicted": True, "predicted_seconds": guess}
            else:
                ref = {"kind": "direct" if tile == 1 else "tiled", "key": use["key"], "tile": tile}
                ref |= {"grid": use["grid"]}
                spec = {**base, "reference": ref, "repeats": repeats, "warmup": 1}
                result = {"reference": ref} | runner(spec | {"cache": str(cache)}, budget["model"])
                result |= {"repeats": repeats, "warmup": 1}
                if result["status"] == "ok":
                    result["spectral_interval"] = use["spectral_interval"]
            add({**base, **result}, old)
    for g in (G, *COARSE):
        for shape in SHAPES:
            if max(shape) <= min(g, max(sizes)):
                timing_of(shape, g)
    return records


def main() -> None:
    one_thread("bench.scaling")
    if "--point" in sys.argv:
        spec = json.loads(sys.argv[sys.argv.index("--point") + 1])
        print(json.dumps((model_point if spec["kind"] == "model" else reference_point)(spec)))
        return
    parser = argparse.ArgumentParser(
        description="Errors and cost of the series truncated at n = 4 against pseudo-MBD on "
        "supercells of the cells of bench.cells (Section sec:results)."
    )
    parser.add_argument("out", type=Path, help="JSON record; a rerun continues it")
    parser.add_argument("--system", required=True, choices=cells.NAMES, help="unit cell")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--max-m", type=int, default=max(SIZES), help="largest supercell m")
    parser.add_argument("--max-atoms", type=int, default=None, help="largest supercell, atoms")
    parser.add_argument("--l-max", type=int, nargs="+", default=list(L_MAX), help="model l_max")
    parser.add_argument("--budget-model", type=float, default=None, help="seconds per point")
    parser.add_argument("--budget-reference", type=float, default=None, help="seconds per point")
    parser.add_argument("--again", action="store_true", help="run the model points again")
    args = parser.parse_args()
    unit, most = len(cells.unit_cell(args.system)), args.max_atoms or math.inf
    sizes = [m for m in SIZES if m <= args.max_m and unit * m**3 <= most]
    budget = {"model": args.budget_model, "reference": args.budget_reference}
    budget = {k: v or BUDGET[args.device][k] for k, v in budget.items()}
    collect(args.out, args.system, args.device, sizes, args.l_max, budget, again=args.again)


if __name__ == "__main__":
    main()
