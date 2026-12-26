"""Summarize matched searches from measure.py --scaling or --solvers."""
import argparse
import csv
from collections import defaultdict
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument("timings", type=argparse.FileType("r"))
parser.add_argument("--compare", choices=["cpu", "cuda", "serial", "parallel"],
                    help="fix the backend to compare solvers, or fix the solver to compare backends")
metric = parser.add_mutually_exclusive_group()
metric.add_argument("--include-load", action="store_true", help="include parsing and feature expansion")
metric.add_argument("--solver-only", action="store_true", help="time only LIBSVM training and validation")
args = parser.parse_args()
groups = defaultdict(dict)
compare_fits = args.compare in ("cpu", "cuda")
left, right = ("serial", "parallel") if compare_fits else ("cpu", "cuda")
for row in csv.DictReader(args.timings):
    if "solver_mode" in row:
        if not args.compare:
            parser.error("select --compare cpu, cuda, serial or parallel for solver timings")
        if row["mode" if compare_fits else "solver_mode"] != args.compare:
            continue
    elif args.compare:
        parser.error("--compare requires solver timings")
    group = groups[row["dataset"], int(row["threads"])]
    key = int(row["pair"]), row["solver_mode" if compare_fits else "mode"], row["state"]
    if key in group:
        raise ValueError(f"duplicate measurement: {key}")
    group[key] = float(row["solver" if args.solver_only else "search"]) + (float(row["load"]) if args.include_load else 0)

print(f"| Dataset | Threads | Search | {left} (s) | {right} (s) | Median {left}/{right} | Range | {right} wins |")
print("| --- | ---: | --- | ---: | ---: | ---: | --- | ---: |")
for (name, budget), runs in sorted(groups.items()):
    if len(runs) != 12:
        raise ValueError(f"incomplete group: {name}, {budget} threads")
    for state in ("cold", "warm", "both"):
        states = ("cold", "warm") if state == "both" else (state,)
        baseline, variant = [
            [sum(runs[pair, mode, s] for s in states) for pair in range(1, 4)]
            for mode in (left, right)
        ]
        ratios = [a / b for a, b in zip(baseline, variant)]
        wins = sum(r > 1 for r in ratios)
        print(f"| {name} | {budget} | {state} | {median(baseline):.3f} | {median(variant):.3f} | "
              f"{median(ratios):.3f}× | {min(ratios):.3f}–{max(ratios):.3f} | {wins}/3 |")
