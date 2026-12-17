"""Table tab:errors, the coordinates of Figure fig:timing and the numbers of Section sec:results,
from the records of bench.scaling (bench/results/scaling_SYSTEM_cuda.json); measures nothing.

Writes tab_errors.tex (body of the table), fig_timing.tex (the addplot lines) and tab_scaling.json
(every value at full precision) to paper/generated/, or to --out.

    python -m scripts.paper.tab_scaling [--water FILE] [--nanotube FILE] [--out DIR]
"""

import argparse
import json
import math
from pathlib import Path

from ase.units import Bohr

from bench import cells
from bench.scaling import L_MAX, grid_of
from scripts.paper import GENERATED, show

RESULTS = Path(__file__).resolve().parents[2] / "bench" / "results"
LABELS = {"water": "water", "nanotube": "bundle"}
GIB = 2**30
COLOURS = ("133;green,183;blue,235", "55;green,138;blue,221", "24;green,95;blue,165")
COLOURS += ("12;green,68;blue,124", "4;green,44;blue,83")


def significant(x: float, digits: int = 2) -> str:
    """x to digits significant digits, trailing zeros kept; a power of ten below 1e-4."""
    if x == 0:
        return "0"
    x = float(f"{x:.{digits - 1}e}")
    e = math.floor(math.log10(abs(x)))
    if abs(x) < 1e-4:
        return rf"{x / 10**e:.{digits - 1}f}\times10^{{{e}}}"
    return f"{x:.{max(0, digits - 1 - e)}f}"


def ok_models(records: list[dict]) -> dict[tuple[int, int], dict]:
    """Finished model records keyed (m, l_max)."""
    done = (r for r in records if r["kind"] == "model" and r["status"] == "ok")
    return {(r["m"], r["setting"]["l_max"]): r for r in done}


def reference(records: list[dict], m: int, grid: int) -> dict | None:
    """The reference record of size m on grid, if it finished."""
    found = (r for r in records if r["kind"] == "reference" and (r["m"], r["grid"]) == (m, grid))
    r = next(found, None)
    return r if r is not None and r["status"] == "ok" else None


def error_row(r: dict) -> dict[str, float]:
    """D_2, D_3, D_4, D, E - E_ref, T in percent of |E_ref|; Delta F_D, Delta F, Delta F_T in
    percent of the RMS reference force."""
    e, ref = r["errors"], r["reference"]
    scale = 100 / abs(ref["energy"])
    out = {
        f"D{n}": (a - b) * scale
        for n, a, b in zip((2, 3, 4), r["model"]["rings"], ref["rings"], strict=True)
    }
    return out | {
        "D": e["decomposition"]["percent"],
        "dE": e["energy"]["percent"],
        "dFD": e["forces_decomposition"],
        "dF": e["forces"],
        "T": e["truncation"]["percent"],
        "dFT": e["forces_truncation"],
    }


def row_cells(v: dict[str, float]) -> list[str]:
    """The printed cells of a row of tab:errors."""
    two = [significant(v[k]) for k in ("D2", "D3", "D4", "D")]
    return [*two, significant(v["dE"], 3), significant(v["dFD"]), significant(v["dF"])]


def table(rows: dict[str, dict[int, dict[str, float]]]) -> str:
    """Body of tab:errors: one block per system, rows l_max."""
    lines = []
    for system, by_l in rows.items():
        first = next(iter(by_l.values()))
        head = rf"{LABELS[system]}, $T={significant(first['T'], 3)}$, "
        head += rf"$\Delta F_T={significant(first['dFT'])}$"
        lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{{head}}}\\"]
        for l_max, v in by_l.items():
            lines.append(" & ".join([f"${l_max}$", *(f"${c}$" for c in row_cells(v))]) + r"\\")
    return "\n".join(lines) + "\n"


def coordinates(points: list[tuple[int, float]]) -> str:
    return " ".join(f"({n},{s:.4g})" for n, s in points)


def figure(series: dict[str, dict[int, list[tuple[int, float]]]], refs: dict) -> str:
    """The addplot lines of fig:timing, one group per system."""
    lines = []
    for system, by_l in series.items():
        lines.append(f"% {system}")
        for colour, (l_max, points) in zip(COLOURS, by_l.items(), strict=True):
            lines.append(
                rf"\addplot[color={{rgb,255:red,{colour}}}, mark=*] coordinates"
                rf" {{{coordinates(points)}}}; % l_max {l_max}"
            )
        lines.append(
            r"\addplot[red!85!black, mark=square*, mark size=1.8pt] coordinates"
            rf" {{{coordinates(refs[system])}}};"
        )
    return "\n".join(lines) + "\n"


def system_values(system: str, records: list[dict]) -> tuple[dict, dict, dict, list]:
    """Values of one system, its rows of tab:errors, its model times and reference times."""
    unit = next(
        r for r in records if r["kind"] == "reference" and r["m"] == 1 and "convergence" in r
    )
    n = unit["n_atoms"]
    atoms = cells.unit_cell(system)
    alpha = float(cells.polarisabilities(atoms).mean())  # Angstrom^3
    rho = len(atoms) / float(atoms.get_volume())
    v = {
        "interval_lo": unit["spectral_interval"][0],
        "interval_hi": unit["spectral_interval"][1],
        "continuum_lo": -8 * math.pi / 3 * rho * alpha,
        "continuum_hi": 4 * math.pi / 3 * rho * alpha,
        "alpha_mean_bohr3": alpha / Bohr**3,
        "grid_change_percent": 100 * unit["convergence"]["energy"][-1],
        "e_ref_mev": 1e3 * unit["energy"] / n,
        "rms_force_mev_per_angstrom": 1e3 * unit["rms_force"],
    }
    v |= {f"e{k}_ref_mev": 1e3 * e / n for k, e in zip((2, 3, 4), unit["rings"], strict=True)}

    models = ok_models(records)
    rows = {l: error_row(models[(1, l)]) for l in L_MAX}
    v["same_at_every_size"] = float(
        all(row_cells(error_row(r)) == row_cells(rows[l]) for (_, l), r in models.items())
    )
    for l, row in rows.items():
        v |= {f"l{l}_{k}": x for k, x in row.items()}

    sizes = sorted({m for m, _ in models})
    times = {
        l: [
            (models[(m, l)]["n_atoms"], models[(m, l)]["seconds"])
            for m in sizes
            if (m, l) in models
        ]
        for l in L_MAX
    }
    largest = {l: max(m for m in sizes if (m, l) in models) for l in L_MAX}
    for l in L_MAX:
        r = models[(largest[l], l)]
        v[f"l{l}_us_per_atom_largest"] = 1e6 * r["seconds"] / r["n_atoms"]
        v[f"l{l}_gib_largest"] = r["peak_memory"] / GIB
        v[f"l{l}_atoms_largest"] = r["n_atoms"]
    big = [1e6 * r["seconds"] / r["n_atoms"] for r in models.values() if r["n_atoms"] > 1e4]
    v |= {"us_per_atom_above_1e4_min": min(big), "us_per_atom_above_1e4_max": max(big)}
    cell_ms = [1e3 * models[(1, l)]["seconds"] for l in L_MAX]
    v |= {"cell_ms_min": min(cell_ms), "cell_ms_max": max(cell_ms)}

    ref_times, ratios = [], []
    for m in sizes:
        ref = reference(records, m, grid_of(m))
        if ref is None:
            continue
        v[f"reference_m{m}_seconds"] = ref["seconds"]
        v[f"reference_m{m}_atoms"] = ref["n_atoms"]
        ref_times.append((ref["n_atoms"], ref["seconds"]))
        ratios += [ref["seconds"] / models[(m, l)]["seconds"] for l in L_MAX if (m, l) in models]
    v |= {"speedup_min": min(ratios), "speedup_max": max(ratios)}
    coarse = reference(records, 1, 8)
    v["reference_grid8_seconds"] = coarse["seconds"]
    v["grid8_change_percent"] = 100 * abs(coarse["energy"] / unit["energy"] - 1)
    cheap = [coarse["seconds"] / models[(1, l)]["seconds"] for l in L_MAX]
    v |= {"speedup_grid8_min": min(cheap), "speedup_grid8_max": max(cheap)}
    for r in records:
        if r["kind"] == "reference" and r.get("predicted_bytes") and r["grid"] == grid_of(r["m"]):
            v[f"reference_m{r['m']}_predicted_gib"] = r["predicted_bytes"] / GIB
            v["device_gib"] = r["memory"] / GIB
    return v, rows, times, ref_times


def run(paths: dict[str, Path] | None = None, out: Path | None = None) -> dict[str, float]:
    """Write tab_errors.tex, fig_timing.tex and tab_scaling.json; return the values."""
    paths = paths or {s: RESULTS / f"scaling_{s}_cuda.json" for s in cells.NAMES}
    out = out or GENERATED
    out.mkdir(parents=True, exist_ok=True)
    values: dict[str, float] = {}
    rows, times, refs = {}, {}, {}
    for system in cells.NAMES:
        records = json.loads(paths[system].read_text())["records"]
        v, rows[system], times[system], refs[system] = system_values(system, records)
        values |= {f"{system}_{k}": x for k, x in v.items()}
    (out / "tab_errors.tex").write_text(table(rows))
    (out / "fig_timing.tex").write_text(figure(times, refs))
    doc = {"sources": {s: p.name for s, p in paths.items()}, "values": values}
    (out / "tab_scaling.json").write_text(json.dumps(doc, indent=1) + "\n")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for system in cells.NAMES:
        parser.add_argument(f"--{system}", type=Path, default=None, help="records of bench.scaling")
    parser.add_argument("--out", type=Path, default=None, help="directory of the outputs")
    args = parser.parse_args()
    paths = {s: getattr(args, s) or RESULTS / f"scaling_{s}_cuda.json" for s in cells.NAMES}
    show(run(paths, args.out))


if __name__ == "__main__":
    main()
