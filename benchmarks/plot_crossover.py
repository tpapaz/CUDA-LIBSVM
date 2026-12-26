"""Visualize paired file-to-model speedup and the observed range at each size."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
folder = parser.parse_args().directory
with (folder / "summary.csv").open() as source:
    rows = list(csv.DictReader(source))

ink, muted = "#172F46", "#465F72"
fig, axes = plt.subplots(1, 2, figsize=(11, 5.9), sharey=True)
fig.subplots_adjust(left=.086, right=.967, top=.72, bottom=.22, wspace=.12)
fig.text(.032, .902, "When does CUDA shorten training?", size=21, color=ink, weight="bold")
fig.text(.034, .841, "Gisette    /    5,000 features    /    8 threads    /    Full run from file to saved RBF model",
         color=muted, size=11)
ceiling = max(float(r["max_ratio"]) for r in rows) + .21
for ax, mode, title in zip(axes, ("prepared", "automatic"), ("Prepared features", "Fold-specific scaling")):
    ax.set_title(title, loc="left", color=ink, size=14, weight="bold", pad=10)
    ax.set_xlim(1350, 6650)
    ax.set_ylim(.2, ceiling)
    ax.set_xticks([2000, 4000, 6000], ["2,000", "4,000", "6,000"])
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}×"))
    ax.tick_params(length=0, pad=8, colors=muted, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#E5ECF1")
    ax.axhline(1., color=ink, lw=1.3, ls="--")
    ax.set_axisbelow(True)
    for state, color, marker in (("cold", "#315C87", "o"), ("warm", "#007669", "s")):
        points = [r for r in rows if r["dataset"] == mode and r["state"] == state]
        x = [int(r["n"]) for r in points]
        y = [float(r["median_ratio"]) for r in points]
        lo = [a - float(r["min_ratio"]) for a, r in zip(y, points)]
        hi = [float(r["max_ratio"]) - a for a, r in zip(y, points)]
        ax.errorbar(x, y, yerr=[lo, hi], lw=2, marker=marker, ms=7, capsize=4, color=color,
                    label="First run" if state == "cold" else "Warm repeat")
        for i, t in enumerate(y):
            top = state == "warm"
            ax.annotate(f"{t:.2f}×", (x[i], t + hi[i] if top else t - lo[i]),
                        xytext=(0, 9 if top else -15), textcoords="offset points", ha="center",
                        va="bottom" if top else "top", color=color, size=10, weight="bold",
                        bbox=dict(fc="white", ec="none", pad=1))
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.978, .983),
           ncol=2, frameon=False, labelcolor=ink)
fig.text(.034, .098, "Above 1× CUDA is faster. Below 1× CPU is faster. The horizontal axis shows training rows.",
         size=11, color=ink)
fig.text(.034, .048, "Points show the median CPU time divided by CUDA time across three pairs. Whiskers show the range.",
         size=10, color=muted)
fig.savefig(folder / "crossover.png", dpi=160)
