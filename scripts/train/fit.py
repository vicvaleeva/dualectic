"""Fit ACE plus long range to the phosphorus data (configs.py).

    python -m scripts.train.fit phosphorus --fetch-only
    python -m scripts.train.fit phosphorus --out runs/p-n4 --n-max 4 [--resume]

The fits of the simulations: bench/jobs/train_all.sh. Options as python -m dualectic.train, plus
--subset, --val-subset and --max-atoms to train on part of the data. The final JSON line gives the
mean time per epoch and its extrapolation to the full training set.
"""

import argparse
import json
import time

import torch

from dualectic.train import cli
from scripts.train import configs, data


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m scripts.train.fit",
        description=__doc__.splitlines()[0],
        formatter_class=cli.HelpFormatter,
    )
    p.add_argument("dataset", choices=("phosphorus",), help="the data set")
    p.add_argument("--fetch-only", action="store_true", help="fetch the data files and stop")
    p.add_argument("--subset", type=int, metavar="N", help="number of training frames")
    p.add_argument("--val-subset", type=int, metavar="N", help="number of validation frames")
    p.add_argument(
        "--max-atoms", type=int, metavar="N", help="only frames of at most this many atoms"
    )
    cli.add_run_options(p)
    p.set_defaults(
        n_max=configs.N_MAX, l_max=configs.L_MAX, rank=configs.RANK, omega0=configs.OMEGA0
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = _arguments(argv)
    torch.set_num_threads(a.threads)
    if a.fetch_only:
        for name in data.SOURCES:
            print(data.fetch(name))
        return
    try:
        group_weights = (
            dict(configs.GROUP_WEIGHTS)
            if a.group_weights is None
            else {}
            if not a.group_weights
            else configs.GROUP_WEIGHTS | cli.data.pairs(a.group_weights, "--group-weights")
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    start = time.perf_counter()
    split = configs.splits(a.seed)
    cli.check_groups(group_weights, split["train"] + split["val"])
    training = configs.subset(split["train"], a.subset, a.max_atoms, a.seed)
    val_size = a.val_subset or (None if a.subset is None else max(8, a.subset // 5))
    validation = configs.subset(split["val"], val_size, a.max_atoms, a.seed)
    header = {"dataset": a.dataset, "read_seconds": time.perf_counter() - start}

    def model_of(ace):
        return configs.model(ace, a.l_max, a.n_max, a.rank, a.seed, a.omega0)

    meta = {"dataset": a.dataset, "subset": a.subset, "max_atoms": a.max_atoms}
    history, _ = cli.launch(
        a,
        configs.SYMBOLS,
        training,
        validation,
        model_of,
        lambda model: configs.order_weights(model.n_max),
        group_weights,
        meta,
        header,
    )
    epochs = [r["seconds"] for r in history if r["epoch"] > 0]
    if epochs:
        n = len(training)
        per_frame = sum(epochs) / len(epochs) / n
        print(
            json.dumps(
                {
                    "seconds_per_epoch": sum(epochs) / len(epochs),
                    "training_frames": n,
                    "seconds_per_training_frame": per_frame,
                    "full_training_set": len(split["train"]),
                    "estimated_seconds_per_full_epoch": per_frame * len(split["train"]),
                }
            )
        )


if __name__ == "__main__":
    main()
