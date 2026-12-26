"""One serial baseline and three paired rounds of each Phase 3 refit."""
import argparse
import os
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("pilot", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--variants-only", action="store_true", help="use an existing baseline")
parser.add_argument("--prefix", nargs=argparse.REMAINDER, default=[])
args = parser.parse_args()
os.environ.update(OPENBLAS_NUM_THREADS="16", OMP_NUM_THREADS="16",
                  OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")


def measure(strategy, repeat, reverse):
    folder = args.results / (f"{strategy}-{repeat}" if strategy else "serial")
    folder.mkdir(parents=True)
    for dataset in ("prepared", "automatic"):
        modes = ("cpu", "cuda")
        if reverse != (dataset == "automatic"):
            modes = modes[::-1]
        for backend in modes:
            dest = folder / f"{dataset}-{backend}"
            command = [*args.prefix, args.pilot.resolve(), backend, dataset, "--parallel",
                       "--verify", "--export", dest]
            if dataset == "automatic":
                command.append("--minmax")
            command.extend(["--refit", strategy or "serial"])
            log = dest.with_suffix(".log")
            with log.open("x") as out:
                subprocess.run(command, check=True, stdout=out)
            with log.open() as f:
                print(dest, next(line for line in f if line.startswith("refit,")).strip(), flush=True)


if args.variants_only:
    if not (args.results / "serial").is_dir():
        parser.error("--variants-only requires a serial results folder")
else:
    measure(None, 0, False)
for i in range(3):
    order = ("omp", "kernel") if i != 1 else ("kernel", "omp")
    for method in order:
        measure(method, i + 1, (method == "kernel") != (i == 1))
