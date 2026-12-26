"""Phase 1/2 checks and alternating search timings on prepared data."""
import argparse
import csv
import hashlib
import os
import statistics
import subprocess
from pathlib import Path


def run(dataset, mode, pair=0, threads=None, solver=None):
    command = [*args.prefix, str(args.exe.resolve()), mode, dataset]
    env = os.environ.copy()
    if threads:
        command.append("--twice")
        env.update(OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
                   OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    if solver:
        command.append("--verify")
        if solver == "parallel":
            command.append("--parallel")
    output = subprocess.run(command, text=True, capture_output=True, env=env)
    if output.returncode:
        raise RuntimeError(f"{dataset} {mode}: {output.stderr}")
    rows = list(csv.reader(output.stdout.splitlines()))
    if threads and rows.pop() != ["threads", str(threads), str(threads)]:
        raise ValueError(f"thread budget mismatch for {threads}")
    if mode == "reference" and dataset == "sample":
        held = [r[1:] for r in rows if r[0] == "held"]
        if len(held) != 1000 or held != heldout.setdefault(dataset, held):
            raise ValueError("inconsistent held-out predictions")
    work = {"reference": ["0", "0"], "cpu-repeat": ["9", "9"]}.get(mode, ["1", "3"])
    for state in (("cold", "warm") if threads else ("cold",)):
        candidates, counts, timing = rows[:10], rows[10], rows[11]
        rows = rows[12:]
        if ([r[0] for r in candidates] != ["candidate"] * 9 + ["best"]
                or candidates != scores.setdefault(dataset, candidates)):
            raise ValueError(f"{dataset} {mode}: score or winner mismatch")
        if counts != ["counts", *work, "45"] or timing[:2] != ["timing", mode]:
            raise ValueError("unexpected work counts or timing")
        extra = [threads, state] if threads else []
        if solver:
            row = rows.pop(0)
            workers = min(threads, 15) if solver == "parallel" else 1
            if row[:2] != ["predictions", str(workers)] or len(row) != 2 + 9 * int(timing[2]):
                raise ValueError(f"{dataset} {mode}: worker or prediction count mismatch")
            labels = ",".join(row[2:]).encode("ascii")
            if labels != predictions.setdefault(dataset, labels):
                raise ValueError(f"{dataset} {mode} {solver}: validation prediction mismatch")
            extra.extend([solver, workers, hashlib.sha256(labels).hexdigest()])
        timings.writerow([dataset, pair, *extra, *timing[1:]])
        log.flush()
        print(dataset, mode, pair, *extra[:3], timing[-1], flush=True)
    return float(timing[-1])


def scaling():
    # Rotate thread order across rounds. Always pair equal budgets.
    budgets = [4, 8, 16]
    for i in range(3):
        for dataset in ("sample", "gisette", "gisette6k", "sample9k"):
            for threads in (budgets if dataset.startswith("gisette") else [8]):
                modes = ("cuda", "cpu") if i % 2 else ("cpu", "cuda")
                if args.solvers:
                    order = ("parallel", "serial") if i % 2 else ("serial", "parallel")
                    for j, solver in enumerate(order):
                        for mode in (modes if j == 0 else modes[::-1]):
                            run(dataset, mode, i + 1, threads, solver)
                else:
                    for mode in modes:
                        run(dataset, mode, i + 1, threads)
        budgets.append(budgets.pop(0))


def baseline():
    run("sample", "reference")
    run("sample", "reference")
    run("check", "reference")
    run("check", "cpu")
    run("check", "cuda")
    for dataset in ("sample", "gisette"):
        ratios = []
        for pair in range(1, 5):
            order = ("cpu", "cuda") if pair % 2 else ("cuda", "cpu")
            seconds = {mode: run(dataset, mode, pair) for mode in order}
            ratios.append(seconds["cpu"] / seconds["cuda"])
        print(dataset, "median paired search speedup", statistics.median(ratios))
        run(dataset, "cpu-repeat")


parser = argparse.ArgumentParser()
parser.add_argument("exe", type=Path)
parser.add_argument("output", type=Path)
study = parser.add_mutually_exclusive_group()
study.add_argument("--scaling", action="store_true", help="compare thread counts and cold vs warm processes")
study.add_argument("--solvers", action="store_true", help="pair serial and parallel fits at each thread budget")
parser.add_argument("--prefix", nargs="+", default=[], help="optional launcher and arguments")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
scores, heldout, predictions = {}, {}, {}
with (args.output / "timings.csv").open("w", newline="") as log:
    timings = csv.writer(log, lineterminator="\n")
    extra = ["threads", "state"] if args.scaling or args.solvers else []
    if args.solvers:
        extra.extend(["solver_mode", "workers", "predictions_sha256"])
    timings.writerow(["dataset", "pair", *extra, *"mode,n,d,load,init,upload,distance,rbf,download,pack,solver,search".split(",")])
    if args.scaling or args.solvers:
        scaling()
    else:
        baseline()
with (args.output / "scores.csv").open("w", newline="") as log:
    writer = csv.writer(log, lineterminator="\n")
    writer.writerow(["dataset", "result", "C", "gamma", "correct"])
    for dataset, rows in scores.items():
        writer.writerows([dataset, *row] for row in rows)
if heldout:
    with (args.output / "heldout.csv").open("w", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["source_row", "label", "prediction"])
        writer.writerows(heldout["sample"])
