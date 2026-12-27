"""Time complete searches at matched sizes. Score the saved models separately."""
import argparse
import os
import subprocess
from pathlib import Path

from prepare import CURVE_SIZES

SIZES = (2000, 4000, 6000)
MODES = ("prepared", "automatic")
BACKENDS = ("cpu", "cuda")
RELEASE_METHODS = ("reference", *BACKENDS)
THREADS = 8


def schedule(release):
    sizes = CURVE_SIZES if release else SIZES
    methods = RELEASE_METHODS if release else BACKENDS
    for i in range(3):
        for j, n in enumerate(sizes[i:] + sizes[:i]):
            for mode in (MODES if (j + i) % 2 == 0 else MODES[::-1]):
                # Each release method starts first, second and third once per workload.
                offset = (i + sizes.index(n) + MODES.index(mode)) % len(methods)
                for backend in methods[offset:] + methods[:offset]:
                    yield i + 1, n, mode, backend


def run(args):
    os.environ.update(OPENBLAS_NUM_THREADS=str(THREADS), OMP_NUM_THREADS=str(THREADS),
                      OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    args.results.mkdir(parents=True)
    for repeat, n, mode, backend in schedule(args.release):
        dataset = f"{mode}-{n}"
        dest = args.results / f"{repeat}-{dataset}-{backend}"
        command = [*args.prefix, args.pilot.resolve(), backend, dataset,
                   "--parallel", "--verify", "--export", dest]
        if not args.release:
            command.append("--twice")
        if mode == "automatic":
            command.append("--minmax")
        if args.release and backend == "cuda":
            command.append("--overlap-init")
        log = dest.with_suffix(".log")
        with log.open("x") as out:
            subprocess.run(command, check=True, stdout=out)
        with log.open() as f:
            totals = [line.strip().split(",")[-1] for line in f if line.startswith("refit,")]
        if len(totals) != (1 if args.release else 2):
            raise ValueError(f"{dest}: unexpected number of exports")
        print(dest, *totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--release", action="store_true", help="compare direct LIBSVM, CPU reuse and CUDA in fresh processes")
    parser.add_argument("--prefix", nargs=argparse.REMAINDER, default=[])
    run(parser.parse_args())
