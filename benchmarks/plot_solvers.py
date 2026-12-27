"""Plot the largest Gisette workload at the highest thread budget (Matplotlib)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path, help="result folder from measure.py --solvers")
args = parser.parse_args()
samples = defaultdict(list)
with (args.directory / "timings.csv").open() as source:
    for r in csv.DictReader(source):
        if r["dataset"] == "gisette6k" and r["threads"] == "16":
            samples[r["state"], r["mode"], r["solver_mode"]].append(float(r["search"]))

ink, muted = "#172F46", "#465F72"
fig, axes = plt.subplots(2, 1, figsize=(9, 7.6), sharex=True)
fig.subplots_adjust(left=.229, right=.962, top=.793, bottom=.155, hspace=.44)
fig.text(.039, .932, "Parallel fits shorten both searches", color=ink, size=21, weight="bold")
fig.text(.04, .886, "Gisette    /    6,000 rows    /    5,000 features    /    16-thread budget", color=muted, size=12)
limit = max(max(times) for times in samples.values()) * 1.21
for ax, state, title in zip(axes, ("cold", "warm"), ("First search", "Second search in the same process")):
    ax.set_title(title, loc="left", size=14, weight="bold", color=ink, pad=10)
    ax.set_xlim(0, limit)
    ax.set_ylim(-.5, 3.9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5ECF1")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=muted, labelsize=11, labelbottom=True)
    for i, (mode, shade) in enumerate((("cpu", "#315C87"), ("cuda", "#007669"))):
        for index, solver in enumerate(("serial", "parallel")):
            values = samples[state, mode, solver]
            if len(values) != 3:
                raise ValueError(f"expected three rounds for {state} {mode} {solver}")
            t = median(values)
            y = 3.35 - 2.35 * i - index
            ax.barh(y, t, height=.65, color=shade, alpha=.53 if not index else 1)
            ax.errorbar(t, y, xerr=[[t-min(values)], [max(values)-t]], color=ink, capsize=4, lw=1.6)
            ax.text(-.09, y, f"{mode.upper()} · {solver}", ha="right", va="center", color=ink, size=12)
            ax.text(max(values)+.09, y, f"{t:.2f} s", va="center", color=ink, size=12, weight="bold")
    ax.set_yticks([])
fig.text(.04, .062, "Median search time in seconds. Whiskers show the range of three runs.", size=11, color=ink)
fig.text(.04, .029, "RTX A6000 and i9-14900K. Excludes input loading, final training and model export.", size=10, color=muted)
fig.savefig(args.directory / "search-times.png", dpi=160)
