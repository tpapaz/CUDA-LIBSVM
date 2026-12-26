"""Phase 1/2 checks and alternating cold-process search timings on prepared data."""
import argparse
import csv
import statistics
import subprocess
from pathlib import Path


def run(dataset, mode, pair=0):
    command = [*args.prefix, str(args.exe.resolve()), mode, dataset]
    output = subprocess.run(command, text=True, capture_output=True)
    if output.returncode:
        raise RuntimeError(f"{dataset} {mode}: {output.stderr}")
    rows = list(csv.reader(output.stdout.splitlines()))
    candidates = [r for r in rows if r[0] in ("candidate", "best")]
    if len(candidates) != 10 or candidates != scores.setdefault(dataset, candidates):
        raise ValueError(f"{dataset} {mode}: score or winner mismatch")
    work = {"reference": ["0", "0"], "cpu-repeat": ["9", "9"]}.get(mode, ["1", "3"])
    if ["counts", *work, "45"] not in rows:
        raise ValueError("unexpected work counts")
    if mode == "reference" and dataset == "sample":
        held = [r[1:] for r in rows if r[0] == "held"]
        if len(held) != 1000 or held != heldout.setdefault(dataset, held):
            raise ValueError("inconsistent held-out predictions")
    timing = next(r for r in rows if r[0] == "timing")
    timings.writerow([dataset, pair, *timing[1:]])
    log.flush()
    print(dataset, mode, pair, timing[-1], flush=True)
    return float(timing[-1])


parser = argparse.ArgumentParser()
parser.add_argument("exe", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--prefix", nargs="+", default=[], help="optional launcher and arguments")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
scores, heldout = {}, {}
with (args.output / "timings.csv").open("w", newline="") as log:
    timings = csv.writer(log, lineterminator="\n")
    timings.writerow("dataset,pair,mode,n,d,load,init,upload,distance,rbf,download,pack,solver,search".split(","))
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
with (args.output / "scores.csv").open("w", newline="") as log:
    writer = csv.writer(log, lineterminator="\n")
    writer.writerow(["dataset", "result", "C", "gamma", "correct"])
    for dataset, rows in scores.items():
        writer.writerows([dataset, *row] for row in rows)
with (args.output / "heldout.csv").open("w", newline="") as log:
    writer = csv.writer(log, lineterminator="\n")
    writer.writerow(["source_row", "label", "prediction"])
    writer.writerows(heldout["sample"])
