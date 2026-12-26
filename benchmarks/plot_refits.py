"""Plot measured file-to-model times and print paired CPU/CUDA ratios."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path, help="directory with training_report.py --refits results")
args = parser.parse_args()
samples = defaultdict(dict)
with (args.directory / "timings.csv").open() as source:
    for row in csv.DictReader(source):
        key = row["dataset"], row["refit"], row["backend"]
        samples[key][int(row["round"])] = float(row["input_to_model"])

ink, muted = "#172F46", "#465F72"
colors = {"cpu": "#315C87", "cuda": "#007669"}
fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.6))
fig.subplots_adjust(left=.215, right=.965, top=.785, bottom=.155, hspace=.51)
fig.text(.035, .93, "Time from input to saved RBF model", color=ink, size=21, weight="bold")
fig.text(.036, .884, "Gisette    /    5,000 features    /    16 threads    /    RTX A6000 and i9-14900K",
         color=muted, size=11)
fig.legend(handles=[Patch(color=c, label=b.upper()) for b, c in colors.items()],
           loc="upper right", bbox_to_anchor=(.973, .853), ncol=2, frameon=False, labelcolor=ink)

for ax, name, title in zip(axes, ("prepared", "automatic"),
                           ("4,000 rows · Prepared features", "6,000 rows · Fold-specific scaling")):
    limit = max(max(s.values()) for k, s in samples.items() if k[0] == name)
    ax.set_title(title, loc="left", size=13, weight="bold", color=ink, pad=10)
    ax.set_xlim(0, 1.21 * limit)
    ax.set_ylim(-.5, 2.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5ECF1")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelcolor=muted, labelsize=10)
    ax.set_yticks([2, 1, 0], ["Serial", "A · OpenMP", "B · Kernel"], size=12, color=ink)
    for y, strategy in enumerate(("kernel", "omp", "serial")):
        cpu, cuda = (samples[name, strategy, mode] for mode in colors)
        ids = {0} if strategy == "serial" else {1, 2, 3}
        if cpu.keys() != ids or cuda.keys() != ids:
            raise ValueError(f"incomplete pairs for {name} {strategy}")
        ratios = [cpu[i] / cuda[i] for i in sorted(ids)]
        print(name, strategy, "paired ratios", *(round(x, 4) for x in ratios), "median", round(median(ratios), 4))
        for offset, times, color in zip((.186, -.186), (cpu, cuda), colors.values()):
            t = median(times.values())
            ax.barh(y + offset, t, height=.32, color=color)
            ax.text(t + limit * .017, y + offset, f"{t:.2f} s", va="center", color=ink, size=11)
fig.text(.035, .064, "Each panel has its own scale in seconds. Shorter bars are faster.", size=11, color=ink)
fig.text(.035, .03, "One serial run per backend. A and B show medians of three runs. Held-out prediction is excluded.",
         size=10, color=muted)
fig.savefig(args.directory / "refits.png", dpi=160)
