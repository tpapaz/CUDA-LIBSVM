"""Run the Phase 3 crossover study. Keep verification and scoring out of the timings."""
import argparse
import os
import subprocess
from pathlib import Path

from prepare import CURVE_SIZES

SIZES = (2000, 4000, 6000)
MODES = ("prepared", "automatic")
BACKENDS = ("cpu", "cuda")
THREADS = 8


def pairs(sizes=SIZES):
    # Rotate sizes. Reverse backend order for the second scaling mode
    # at each size and alternate it across rounds.
    for i in range(3):
        for j, n in enumerate(sizes[i:] + sizes[:i]):
            for mode in (MODES if (j + i) % 2 == 0 else MODES[::-1]):
                reverse = (i + sizes.index(n) + MODES.index(mode)) % 2
                for backend in (BACKENDS[::-1] if reverse else BACKENDS):
                    yield i + 1, n, mode, backend


def run(args):
    os.environ.update(OPENBLAS_NUM_THREADS=str(THREADS), OMP_NUM_THREADS=str(THREADS),
                      OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    args.results.mkdir(parents=True)
    for repeat, n, mode, backend in pairs(CURVE_SIZES if args.release else SIZES):
        dataset = f"{mode}-{n}"
        dest = args.results / f"{repeat}-{dataset}-{backend}"
        command = [*args.prefix, args.pilot.resolve(), backend, dataset,
                   "--parallel", "--twice", "--verify", "--export", dest]
        if mode == "automatic":
            command.append("--minmax")
        if args.release and backend == "cuda":
            command.append("--overlap-init")
        log = dest.with_suffix(".log")
        with log.open("x") as out:
            subprocess.run(command, check=True, stdout=out)
        with log.open() as f:
            totals = [line.strip().split(",")[-1] for line in f if line.startswith("refit,")]
        if len(totals) != 2:
            raise ValueError(f"{dest}: expected cold and warm exports")
        print(dest, *totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--release", action="store_true", help="include 1,000 rows and use production startup")
    parser.add_argument("--prefix", nargs=argparse.REMAINDER, default=[])
    run(parser.parse_args())
