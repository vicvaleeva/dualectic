"""Tests of the two training stages, the warm-up, the short-range-only fit, the command line,
the start from a saved model and the phosphorus fits (scripts/train, bench/jobs/train_all.sh)."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import ase.io
import numpy as np
import pytest
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from test_train import _mixed_frames, _run, _same

from dualectic import train
from dualectic.train import batches, cli, core, errors, loop, models
from scripts.train import configs, fit

F64 = torch.float64
REPO = Path(__file__).resolve().parents[1]
WEIGHTS = (2.0, 0.7, 0.3)


def test_stage2_epoch():
    """A fraction counts epochs of stage 1, a number >= 1 is the first epoch of stage 2."""
    assert loop.stage2_epoch(loop.Settings(epochs=100, stage2=0.75)) == 76
    assert loop.stage2_epoch(loop.Settings(epochs=100, stage2=10)) == 10
    assert loop.stage2_epoch(loop.Settings(stage2=0)) == 0
    s = loop.Settings(stage2=0)
    assert loop.stage_weights(WEIGHTS, s, 0) == WEIGHTS


def test_stage_switch(tmp_path, monkeypatch):
    """Stage 2 begins at its epoch with its weights, learning rates times stage2_lr and a
    fresh count of patience; the readout is solved again each epoch with the weights of the
    stage."""
    solved, solve = [], loop._solve
    monkeypatch.setattr(loop, "_solve", lambda g, *a: (solved.append(g.weights), solve(g, *a)))
    kw = {"stage2": 3, "warmup": 0, "weights": WEIGHTS, "stage2_factors": (10.0, 1.0, 0.5)}
    _, history = _run(tmp_path, "stages", 4, **kw)
    assert [h["stage"] for h in history] == [1, 1, 1, 2, 2]
    one, two = (0.2, 7.0, 0.3), (20.0, 0.7, 0.15)
    assert solved == [pytest.approx(w, rel=1e-15) for w in (one, one, one, two, two)]
    for h in history:
        expected = one if h["stage"] == 1 else two
        assert h["weights"] == pytest.approx(expected, rel=1e-15)
    s = loop.Settings()
    assert history[3]["lr"][:2] == [s.lr * s.stage2_lr, s.lr_readout * s.stage2_lr]
    assert history[3]["bad_epochs"] == 0 and history[3]["best"] == history[3]["val"]["loss"]
    assert history[3]["steps"] < history[2]["steps"]
    assert all({"e_rmse", "f_rmse", "s_rmse"} <= set(h["val"]) for h in history)


def test_resume_across_switch_and_warmup(tmp_path):
    """Stopped inside the warm-up or at the switch and resumed: bit for bit the uninterrupted
    run of two stages."""
    kw = {"stage2": 3, "warmup": 5}
    full, history = _run(tmp_path, "full", 4, **kw)
    assert history[1]["steps"] < 5 and history[3]["stage"] == 2
    for epochs in (1, 3):
        _run(tmp_path, "split", epochs, resume=True, **kw)
    resumed, again = _run(tmp_path, "split", 4, resume=True, **kw)
    assert _same(full, resumed)
    assert [h["val"] for h in history] == [h["val"] for h in again]
    assert [h["steps"] for h in history] == [h["steps"] for h in again]


def test_two_stages_with_a_worker(tmp_path):
    """One worker process equals the in-process loop across the switch of weights."""
    kw = {"stage2": 2, "warmup": 2}
    inline, _ = _run(tmp_path, "inline", 2, **kw)
    pooled, _ = _run(tmp_path, "pooled", 2, workers=1, **kw)
    assert _same(inline, pooled)


def test_patience_ends_stage1(tmp_path):
    """Stage 1 out of patience starts stage 2, from the best stage-1 state."""
    zero = {"lr": 0.0, "lr_readout": 0.0, "lr_long_range": 0.0, "lr_series": 0.0}
    model, history = _run(tmp_path, "p", 10, stage2=8, patience=2, resolve_every=0, **zero)
    assert [h["stage"] for h in history] == [1, 1, 1, 2, 2, 2]
    first, *_ = train.load(tmp_path / "p" / "best_stage1.pt")
    pairs = zip(first.ace.parameters(), model.ace.parameters(), strict=True)
    assert all(torch.equal(p, q) for p, q in pairs)


def test_stage2_starts_from_the_best_stage1_state(tmp_path):
    """With stage-1 losses rising and stage2_lr 0, the run ends at best_stage1.pt, not at the
    last stage-1 state."""
    kw = {"stage2": 4, "stage2_lr": 0.0, "warmup": 0, "lr": 0.3, "lr_readout": 0.3}
    last, _ = _run(tmp_path, "a", 3, resolve_every=0, **kw)
    end, history = _run(tmp_path, "b", 4, resolve_every=0, **kw)
    assert min(h["val"]["loss"] for h in history[:4]) < history[3]["val"]["loss"]
    best, *_ = train.load(tmp_path / "b" / "best_stage1.pt")
    assert _same(end, best) and not _same(end, last)


def test_best_is_a_stage2_state(tmp_path):
    """After stage 2, best.pt is the best state by the stage-2 loss, even where stage-1 losses
    are smaller numbers; best_stage1.pt keeps the stage-1 one."""
    big = {"stage2": 3, "stage2_factors": (1e3, 1e3, 1e3), "stage1_factors": (1.0, 1.0, 1.0)}
    _, history = _run(tmp_path, "b", 4, weights=WEIGHTS, **big)
    stage2 = [h for h in history if h["stage"] == 2]
    assert min(h["val"]["loss"] for h in stage2) > max(h["val"]["loss"] for h in history[:3])
    frames = _mixed_frames(3, 8)
    e0 = core.reference_energies(frames[:6], 2)
    losses = {}
    for name in ("best.pt", "best_stage1.pt"):
        model, *_ = train.load(tmp_path / "b" / name)
        g = loop._Gradients(model, frames, e0, WEIGHTS, None, [0] * 8, False, 2)
        errors = g.errors(range(6, 8))
        losses[name] = loop.summarise(errors, frames[6:], stage2[0]["weights"])["loss"]
    best = min(h["val"]["loss"] for h in stage2)
    assert losses["best.pt"] == pytest.approx(best, rel=1e-9)
    assert losses["best_stage1.pt"] != pytest.approx(best, rel=1e-9)


@pytest.mark.slow
def test_version_2_checkpoint_resumes_as_one_stage(tmp_path):
    """A checkpoint of version 2 continues as one stage without warm-up, also when resumed
    again from the checkpoint it wrote."""
    full, history = _run(tmp_path, "full", 4, stage2=0, warmup=0)
    _run(tmp_path, "old", 2, stage2=0, warmup=0)
    path = tmp_path / "old" / "checkpoint.pt"
    state = torch.load(path, weights_only=True)
    state["version"], state["weights"] = 2, state.pop("base")
    del state["stage"], state["steps"]
    torch.save(state, path)
    _run(tmp_path, "old", 3, resume=True)
    resumed, again = _run(tmp_path, "old", 4, resume=True)
    assert _same(full, resumed) and [h["val"] for h in history] == [h["val"] for h in again]


def test_resume_keeps_the_switch(tmp_path):
    """The epoch of stage 2 is the one the run began with, whatever --stage2 a resume gives."""
    _run(tmp_path, "one", 2, stage2=0)
    _, history = _run(tmp_path, "one", 4, resume=True)
    assert [h["stage"] for h in history] == [1] * 5
    _run(tmp_path, "two", 2, stage2=3)
    _, history = _run(tmp_path, "two", 4, resume=True, stage2=0)
    assert [h["stage"] for h in history] == [1, 1, 1, 2, 2]


def test_warmup_scales_the_first_steps():
    """Adam's first step moves by the learning rate times warm; the scheduled rate stays."""
    model = _model(n_max=0)
    theta = loop._theta(model, 0.1)
    optimiser = torch.optim.Adam([{"params": [model.ace.readout], "lr": 0.5}])
    before = model.ace.readout.detach().clone()
    grads = {n: torch.ones_like(p) for n, p in model.named_parameters()}
    loop._step(model, theta, 0.1, optimiser, grads, 1, 0.25)
    step = (before - model.ace.readout.detach()).abs()
    assert torch.allclose(step, torch.full_like(step, 0.125), rtol=1e-6)
    assert optimiser.param_groups[0]["lr"] == 0.5


ALPHA = {"H": 4.5, "C": 8.6}


def _model(**kw) -> torch.nn.Module:
    """A small model of species H, C (the ACE of _ace(5))."""
    return models.new_model(("H", "C"), ALPHA, (4, 4, 2, 3, 2, 4.0), 2, rank=None, **kw)


def test_model_starting_values():
    """new_model: every atom has the starting polarisability of its species, whatever its
    neighbours; the other ACE parameters are those drawn without the reset; omega0 in Hartree;
    the phosphorus fits start at the order weights of configs."""
    from ase.units import Bohr, Hartree

    assert _model().omega0.item() == pytest.approx(0.43 * Hartree, rel=1e-14)
    assert _model(omega0=0.5).omega0.item() == 0.5 * Hartree
    assert torch.equal(_model().series, 1 / torch.arange(2, 5, dtype=F64))
    with pytest.raises(ValueError, match="polarisability"):
        models.new_model(("H", "C"), {"H": 4.5})
    assert not models.new_model(("H", "C"), None, n_max=0).long_range

    assert configs.POLARISABILITY["P"] == 21.0 and configs.OMEGA0 == 0.43
    for n_max, c in configs.ORDER_WEIGHTS.items():
        s = configs.model(n_max=n_max).series
        assert torch.allclose(s * torch.arange(2, n_max + 1), torch.tensor(c, dtype=F64))

    model, frames = _model(), _mixed_frames(1, 3)
    for f, edges in zip(frames, core._lists(model, frames), strict=True):
        _, log_alpha = model.ace(f.positions, f.species, f.cell, edges)
        expected = torch.tensor([ALPHA[s] for s in ("H", "C")], dtype=F64)
        assert torch.allclose(log_alpha.exp() / Bohr**3, expected[f.species], rtol=1e-13)
    plain = models.ACE(2, 4, 4, 2, 3, 2, 4.0, torch.Generator().manual_seed(0))
    assert torch.equal(plain.readout[..., 0], model.ace.readout[..., 0])
    assert torch.equal(plain.radial, model.ace.radial)


def test_short_range_only_fit(tmp_path):
    """n_max 0: no long-range term or parameters in the optimiser; the fit runs, saves, loads and
    evaluates."""
    model = _model(n_max=0)
    assert not model.long_range and not model._rings
    theta = loop._theta(model, 0.1)
    groups = loop._groups(model, theta, loop.Settings())
    ids = {id(p) for g in groups for p in g["params"]}
    assert len(groups) == 2 and ids.isdisjoint({id(model.eta), id(model.omega0), id(theta)})
    frames = _mixed_frames(3, 8)
    eta = model.eta.detach().clone()
    s = loop.Settings(epochs=3, batch_size=2, solve_frames=2, seed=4, stage2=2, warmup=2)
    history = train.train_model(model, ["H", "C"], frames[:6], frames[6:], tmp_path, s, log=len)
    assert torch.equal(model.eta.detach(), eta) and history[-1]["stage"] == 2
    loaded, species, e0_loaded, _ = train.load(tmp_path / "best.pt")
    assert not loaded.long_range and core.spec(loaded) == core.spec(model)
    table = errors.errors_by_group(loaded, frames[6:], e0_loaded)
    best = min(h["val"]["loss"] for h in history if h["stage"] == 2)
    best_record = next(h for h in history if h["val"]["loss"] == best)
    assert table["all"]["e"] == pytest.approx(1000 * best_record["val"]["e_rmse"], rel=1e-9)
    assert batches.buckets(loaded, frames)  # the batch plan works without rings


def test_fit_arguments():
    """fit.py takes n_max 0 and the triples of factors; the defaults of the loop."""
    a = fit._arguments(["phosphorus", "--n-max", "0", "--stage1-factors", "1", "2", "3"])
    assert a.n_max == 0 and list(a.stage1_factors) == [1.0, 2.0, 3.0]
    assert a.stage2_factors == loop.Settings().stage2_factors and a.warmup == 300
    assert a.resolve_every == 1 and a.patience == 30 and a.plateau_patience == 10
    assert (a.rank, a.l_max, a.omega0, a.ace) == (16, 5, 0.43, None)
    assert fit._arguments(["phosphorus", "--rank", "none"]).rank is None
    assert fit._arguments(["phosphorus", "--ace", "16,8,3,4,8,5.0"]).ace == (16, 8, 3, 4, 8, 5.0)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_launcher_dry_run(tmp_path):
    """train_all.sh parses and, in a dry run, prints five sbatch lines: phase 1, then four fits
    that wait for it and start from its best.pt; fit.py accepts their arguments."""
    script = REPO / "bench" / "jobs" / "train_all.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    env = {"PATH": "/usr/bin:/bin", "DUALECTIC_ROOT": str(tmp_path), "DUALECTIC_DRY_RUN": "1"}
    out = subprocess.run(
        ["bash", str(script), "--account=x", "--", "--seed", "7"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stderr.splitlines()
    assert len(out) == 5 and all(" phosphorus " in x for x in out)
    assert all(line.rstrip().endswith("--seed 7") for line in out)
    assert all(
        line.startswith("sbatch --parsable --time=") and "--account=x" in line for line in out
    )
    assert "--n-max 0" in out[0] and "--dependency" not in out[0] and "--init" not in out[0]
    for k, line in enumerate(out[1:]):
        assert "--dependency=afterok:JOBID-phosphorus-phase1" in line
        assert f"--init {tmp_path}/phosphorus-phase1/best.pt" in line and "--epochs 30 " in line
        assert f"--n-max {(0, 2, 3, 4)[k]} " in line
    for line in out:  # the options after train_fit.sh are options of fit.py
        options = line.split("bench/jobs/train_fit.sh ")[1].replace("\\,", ",").split()
        args = fit._arguments([*options, "--out", "x"])
        assert args.solve_frames == 0 and args.resolve_every == 0 and len(args.weights) == 3
    assert not list(tmp_path.iterdir())  # nothing created in a dry run


FAST = ["--solve-frames", "0", "--resolve-every", "0", "--warmup", "0", "--stage2", "0"]


def _write(path: Path, frames) -> Path:
    """frames as extended XYZ (energy, forces, Voigt stress, config_type = group)."""
    out = []
    for f in frames:
        cell = None if f.cell is None else f.cell.numpy()
        atoms = ase.Atoms(
            [("H", "C")[z] for z in f.species.tolist()],
            f.positions.numpy(),
            cell=cell,
            pbc=cell is not None,
        )
        results = {"energy": f.energy.item(), "forces": f.forces.numpy()}
        if f.stress is not None:
            s = f.stress.numpy()
            results["stress"] = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
        atoms.calc = SinglePointCalculator(atoms, **results)
        atoms.info["config_type"] = f.group
        out.append(atoms)
    ase.io.write(path, out, format="extxyz")
    return path


def _fit(tmp_path: Path, out: str, *args: str) -> None:
    """python -m dualectic.train on _mixed_frames(3, 8), six for training, two for validation."""
    frames = _mixed_frames(3, 8)
    train_file, valid_file = tmp_path / "train.xyz", tmp_path / "valid.xyz"
    if not train_file.exists():
        _write(train_file, frames[:6])
        _write(valid_file, frames[6:])
    common = ["--valid", str(valid_file), "--alpha", "H=4.5", "C=8.6", "--l-max", "2"]
    small = ["--ace", "4,4,2,3,2,4.0", "--rank", "none"]
    cli.main([str(train_file), "--out", str(tmp_path / out), *common, *small, *args])


def _read(tmp_path: Path) -> list:
    return [train.data.read(tmp_path / f"{n}.xyz", ["H", "C"]) for n in ("train", "valid")]


def test_command_line_help(capsys):
    """--help lists every option with a one-line text."""
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    for option in ("--alpha", "--valid-fraction", "--energy-key", "--stage2-lr", "--init"):
        assert option in text


def test_command_line_refusals(tmp_path):
    """Missing polarisabilities, a bad --valid-fraction and unknown groups end the command."""
    _write(tmp_path / "t.xyz", _mixed_frames(3, 16))
    base = [str(tmp_path / "t.xyz"), "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit, match="polarisability"):
        cli.main([*base, "--alpha", "H=4.5"])
    with pytest.raises(SystemExit, match="valid-fraction"):
        cli.main([*base, "--alpha", "H=4.5", "C=8", "--valid-fraction", "0.01"])
    with pytest.raises(SystemExit, match="no frame of the groups"):
        cli.main([*base, "--alpha", "H=4.5", "C=8", "--group-weights", "A=2"])


def test_init_from_a_short_range_model(tmp_path):
    """--init: the same short-range architecture gives the saved model's energies and forces;
    with the long-range term, the ACE is the file's and the rest at its defaults; the
    polarisabilities start at the values of the run, not of the short-range file. Provenance:
    the file's name and sha256, no directory."""
    _fit(tmp_path, "one", "--n-max", "0", "--epochs", "1", *FAST)
    path = tmp_path / "one" / "best.pt"
    saved, *_ = train.load(path)
    _fit(tmp_path, "sr", "--n-max", "0", "--init", str(path), "--epochs", "0", *FAST)
    model, _, _, meta = train.load(tmp_path / "sr" / "best.pt")
    f = _read(tmp_path)[1][1]
    a, b = (m(f.positions, f.cell, f.species) for m in (saved, model))
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))  # energy, forces, stress
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta["init"] == {"file": "best.pt", "sha256": digest}
    assert meta["settings"]["init"] == "best.pt"
    assert meta["settings"]["out"] == "sr" and str(tmp_path) not in json.dumps(meta)
    _fit(tmp_path, "lr", "--n-max", "3", "--init", str(path), "--epochs", "0", *FAST)
    model, *_ = train.load(tmp_path / "lr" / "best.pt")
    assert model.long_range and _same(model.ace, saved.ace)
    fresh = _model(n_max=3)
    rest = [(n, p) for n, p in model.named_parameters() if not n.startswith("ace.")]
    assert rest and all(torch.equal(p, fresh.get_parameter(n)) for n, p in rest)
    assert not _same(fresh.ace, saved.ace)
    assert torch.equal(model.ace.readout[..., 1], fresh.ace.readout[..., 1])
    _fit(
        tmp_path,
        "c",
        "--n-max",
        "3",
        "--init",
        str(path),
        "--epochs",
        "0",
        *FAST,
        "--alpha",
        "H=4.5",
        "C=7.5",
    )
    model, *_ = train.load(tmp_path / "c" / "best.pt")
    assert not torch.equal(model.ace.readout[..., 1], fresh.ace.readout[..., 1])
    assert torch.equal(model.ace.readout[..., 0], saved.ace.readout[..., 0])


def test_ring_order_5(tmp_path):
    """--n-max 5 trains with the factors of --rank-high; the model file keeps the rank."""
    _fit(tmp_path, "five", "--n-max", "5", "--epochs", "1", *FAST)
    model, *_ = train.load(tmp_path / "five" / "best.pt")
    assert model.n_max == 5 and model.rank_high == 12 and len(model.series) == 4
    spec = core.spec(model)
    assert spec["rank_high"] == 12 and "rank_high" not in core.spec(configs.model(n_max=4))
    record = json.loads((tmp_path / "five" / "log.jsonl").read_text().splitlines()[-1])
    assert np.isfinite(record["val"]["loss"])
    with pytest.raises(FileNotFoundError, match="make_ring_factors.py"):
        _fit(tmp_path, "none", "--n-max", "5", "--rank-high", "7", "--epochs", "0", *FAST)
    with pytest.raises(FileNotFoundError, match="make_ring_factors.py"):
        _fit(tmp_path, "six", "--n-max", "6", "--epochs", "0", *FAST)
    with pytest.raises(SystemExit):
        _fit(tmp_path, "one", "--n-max", "1", "--epochs", "0", *FAST)


def test_omega0_option(tmp_path):
    """--omega0 (Hartree) is the starting frequency of the fit."""
    from ase.units import Hartree

    _fit(tmp_path, "o", "--n-max", "2", "--omega0", "0.5", "--epochs", "0", *FAST)
    model, _, _, meta = train.load(tmp_path / "o" / "best.pt")
    assert model.omega0.item() == 0.5 * Hartree and meta["settings"]["omega0"] == 0.5


def test_weights_option(tmp_path):
    """--weights are the base weights: the log has them times the factors of the stage."""
    args = ["--n-max", "0", "--epochs", "1", "--weights", "1", "100", "2"]
    stages = ["--stage2", "5", "--stage1-factors", "3", "1", "1"]
    _fit(tmp_path, "w", *args, *FAST[:-2], *stages)
    record = json.loads((tmp_path / "w" / "log.jsonl").read_text().splitlines()[-1])
    assert record["weights"] == [3.0, 100.0, 2.0]


def test_group_weights(tmp_path, monkeypatch):
    """Frames carry the weight of their group times atom count over the mean, in the training
    and the validation loss; the weights are recorded with the model. Phosphorus: (0.2 /
    sigma)^2 of the force regularisation of the GAP-20 fit."""
    w = configs.GROUP_WEIGHTS
    assert w["2D"] == w["cryst_dist"] == pytest.approx(400 / 9)
    assert (w["rss_3c"], w["rss_200"]) == pytest.approx((4.0, 1.0))
    assert (w["rss_005"], w["rss_rnd"]) == pytest.approx((4 / 9, 0.25))
    assert w["liq_12_03_01_liqP4"] == w["liq_12_03_02_network"] == pytest.approx(4 / 9)
    assert w["phosphorus_ribbons"] == pytest.approx(0.16) and "phosphorene" not in w

    seen = {}

    def run(model, species, training, validation, directory, settings, e0, *rest):
        seen["weights"] = [f.weight for f in training + validation]
        seen["e0"], seen["meta"] = e0, rest[-1]
        return []

    monkeypatch.setattr(cli, "train_model", run)
    _fit(tmp_path, "g", "--n-max", "0", "--group-weights", "g0=3", "g1=0.5")
    training, validation = _read(tmp_path)
    frames = training + validation
    scale = [len(f.species) * 6 / sum(len(g.species) for g in training) for f in frames]
    group = {"g0": 3.0, "g1": 0.5, "g2": 1.0}
    expected = [group[f.group] * x for f, x in zip(frames, scale, strict=True)]
    assert seen["weights"] == pytest.approx(expected)
    assert seen["meta"]["group_weights"] == {"g0": 3.0, "g1": 0.5}
    assert torch.equal(seen["e0"], core.reference_energies(training, 2))
    _fit(tmp_path, "g", "--n-max", "0")
    assert seen["weights"] == [1.0] * 8 and seen["meta"]["group_weights"] == {}


def test_phosphorus_group_weight_options(monkeypatch):
    """fit.py: the GAP-20 weights by default, single ones replaced, none with an empty list."""
    seen = []

    def check(weights, frames):
        seen.append(weights)
        raise KeyboardInterrupt

    monkeypatch.setattr(configs, "splits", lambda seed: {"train": [], "val": []})
    monkeypatch.setattr(fit.cli, "check_groups", check)
    for extra in ([], ["--group-weights", "2D=7"], ["--group-weights"]):
        with pytest.raises(KeyboardInterrupt):
            fit.main(["phosphorus", "--out", "x", *extra])
    assert seen == [configs.GROUP_WEIGHTS, configs.GROUP_WEIGHTS | {"2D": 7.0}, {}]


def test_resume_needs_the_same_group_weights(tmp_path):
    """A run resumes only with the group weights recorded in its best.pt."""
    args = ["--n-max", "0", "--epochs", "1", "--group-weights", "g0=2", *FAST]
    _fit(tmp_path, "r", *args)
    _fit(tmp_path, "r", *args, "--resume")
    with pytest.raises(SystemExit, match="started with the group weights"):
        _fit(tmp_path, "r", "--n-max", "0", "--epochs", "1", *FAST, "--resume")


def test_weighted_frames_weigh_the_loss():
    """A frame of weight c counts c times: in core.loss, in the batched terms and in the
    validation loss of the loop."""
    model = _model(n_max=0)
    frames = [f._replace(weight=1.0) for f in _mixed_frames(1, 2)]
    e0 = core.reference_energies(frames, 2)
    one = [core.loss(model, [f], e0, WEIGHTS).item() for f in frames]
    heavy = [frames[0]._replace(weight=5.0), frames[1]]
    expected = (5 * one[0] + one[1]) / 2
    assert core.loss(model, heavy, e0, WEIGHTS).item() == pytest.approx(expected)
    terms = batches.accumulate(model, heavy, e0, WEIGHTS, core._lists(model, heavy))
    assert terms.tolist() == pytest.approx([5 * one[0], one[1]])
    found = [core.frame_errors(model, f, e0) for f in heavy]
    assert loop.summarise(found, heavy, WEIGHTS)["loss"] == pytest.approx(expected)
    assert loop.summarise(found, frames, WEIGHTS)["loss"] == pytest.approx(sum(one) / 2)


def test_init_refusals_and_resume(tmp_path):
    """--init refuses another ACE, a file without an ACE, other training frames and a solve; a
    resumed run continues from its checkpoint as the uninterrupted one, without reading --init,
    and keeps the recorded provenance."""
    _fit(tmp_path, "one", "--n-max", "0", "--epochs", "1", *FAST)
    init = ["--n-max", "3", "--init", str(tmp_path / "one" / "best.pt")]
    with pytest.raises(ValueError, match="ACE of .*ACE of the model"):
        _fit(tmp_path, "x", *init, "--epochs", "0", *FAST, "--ace", "4,4,2,2,2,4.0")
    with pytest.raises(SystemExit, match="--solve-frames 0"):
        _fit(tmp_path, "x", *init, "--epochs", "0", "--stage2", "0")
    bare = _model(n_max=3)
    bare.ace = None
    train.save(tmp_path / "bare.pt", bare, ["H", "C"], torch.zeros(2, dtype=F64), {})
    with pytest.raises(ValueError, match="no short-range ACE"):
        _fit(tmp_path, "x", "--init", str(tmp_path / "bare.pt"), *FAST)
    _write(tmp_path / "other.xyz", _mixed_frames(4, 8))
    with pytest.raises(ValueError, match="other training frames"):
        cli.main(
            [
                str(tmp_path / "other.xyz"),
                "--out",
                str(tmp_path / "x"),
                "--alpha",
                "H=4.5",
                "C=8.6",
                "--valid",
                str(tmp_path / "valid.xyz"),
                "--l-max",
                "2",
                "--rank",
                "none",
                *init,
                "--epochs",
                "0",
                *FAST,
            ]
        )
    _fit(tmp_path, "full", *init, "--epochs", "2", *FAST)
    _fit(tmp_path, "split", *init, "--epochs", "1", *FAST)
    digest = train.load(tmp_path / "split" / "best.pt")[3]["init"]
    gone = ["--n-max", "3", "--init", str(tmp_path / "gone.pt")]  # not read by a resumed run
    _fit(tmp_path, "split", *gone, "--epochs", "2", "--resume", *FAST)
    assert train.load(tmp_path / "split" / "best.pt")[3]["init"] == digest
    logs = [(tmp_path / d / "log.jsonl").read_text().splitlines() for d in ("full", "split")]
    vals = [[json.loads(line)["val"] for line in log] for log in logs]
    assert len(vals[0]) == 3 and vals[0] == vals[1]
