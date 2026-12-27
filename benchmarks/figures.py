"""Rebuild the six v2 figures from checked-in observations. No GPU is required."""
import math
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from measure_crossover import pairs
from prepare import CURVE_SIZES
from startup import BASE, PASSES, schedule
from study import PRIMARY
from study_report import read, validate

INK, DIM, GRID = "#122e42", "#455f70", "#dbe6ea"
CPU, GPU, OTHER = "#345f9a", "#007869", "#8095a6"
LABELS = ("4,000 prepared rows", "6,000 scaled rows")
RELEASE = BASE.parent / "release"


def page(number, title, note):
    fig = plt.figure(figsize=(11, 5.65), facecolor="white")
    fig.set_label(title)
    fig.text(.04, .925, f"CUDA-LIBSVM    /    {number:02d}", color=GPU, weight="bold", size=11)
    fig.text(.96, .925, "RBF C-SVC" if number == 1 else "GISETTE     /     5,000 FEATURES",
             ha="right", color=DIM, size=10, weight="bold")
    fig.text(.04, .818, title, color=INK, size=19, weight="bold")
    fig.add_artist(Line2D([.04, .96], [.125, .125], color=GRID, lw=1))
    fig.text(.04, .054, note, color=DIM, size=10)
    return fig


def panels(fig, titles=LABELS, left=.10, top=.66, bottom=.26, gap=.11):
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=left, right=.955, top=top, bottom=bottom, wspace=gap / .39)
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", size=12, weight="bold", color=INK, pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=DIM, labelsize=10)
        ax.set_axisbelow(True)
    return axes


def workflow():
    fig = page(1, "From training rows to a LIBSVM model",
               "Prepared data uses one distance matrix. Automatic scaling uses one per fold and a fresh one for refitting.")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    def box(x, y, kind, title, lines, color, background):
        ax.add_patch(Rectangle((x, y), .205, .252, facecolor=background))
        ax.add_line(Line2D([x, x+.205], [y+.252]*2, color=color, lw=2.2))
        ax.text(x+.014, y+.197, kind, color=color, size=9.4, weight="bold")
        ax.text(x+.014, y+.144, title, color=INK, size=12, weight="bold")
        ax.text(x+.014, y+.103, lines, color=INK, size=10, va="top", linespacing=1.36)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.45, color=DIM))

    host = CPU, "#edf3fb"
    device = GPU, "#e5f5f0"
    box(.04, .49, "CPU   /   INPUT", "Read the data", "Assign folds and fit\noptional scale ranges.", *host)
    box(.04, .166, "CUDA   /   STARTUP", "Initialize CUDA", "Use the caller’s device\nwhile the reader runs.", *device)
    box(.278, .166, "GPU   /   DISTANCES", "Compute once", "Keep squared distances\non the device.", *device)
    box(.516, .166, "GPU   /   RBF", "Vary gamma", "Build kernel rows and\ntransfer them in blocks.", *device)
    box(.516, .49, "CPU   /   SEARCH", "Compare costs", "Reuse the kernel for\neach value of C.", *host)
    box(.754, .49, "CPU   /   TRAINING", "Refit the winner", "Use all training rows\nand the selected C, γ.", *host)
    box(.754, .166, "OUTPUT", "Save the model", "Write scores, folds and\nan optional range file.", DIM, "#eff2f4")
    ax.plot([.245, .38], [.616, .616], color=DIM, lw=1.45)
    ax.text(.316, .647, "Upload", ha="center", size=10.4, weight="bold", color=DIM)
    arrow((.38, .62), (.38, .422))
    arrow((.245, .292), (.278, .292))
    arrow((.483, .292), (.516, .292))
    arrow((.619, .418), (.619, .49))
    arrow((.721, .616), (.754, .616))
    arrow((.856, .49), (.856, .42))
    return fig


def runtime():
    rows = read(RELEASE / "curve.csv")
    if [(int(r["round"]), int(r["n"]), r["dataset"], r["backend"]) for r in rows] != list(pairs(CURVE_SIZES)):
        raise ValueError("unexpected runtime curve schedule")
    fig = page(2, "Time to a saved model by training size",
               "RTX A6000 and eight CPU cores. Points show three-run medians. Whiskers span the minimum and maximum.")
    axes = panels(fig, ("Prepared features", "Fold-specific scaling"), bottom=.275)
    for name, ax in zip(PRIMARY, axes):
        for backend, label, color, shape in (("cpu", "Optimized CPU", CPU, "o"), ("cuda", "CUDA 13.5.1", GPU, "s")):
            runs = [[float(r["input_to_model"]) for r in rows
                     if (r["dataset"], r["backend"], int(r["n"])) == (name, backend, n)] for n in CURVE_SIZES]
            if any(not (0 < x < math.inf) for sample in runs for x in sample):
                raise ValueError("invalid input-to-model time")
            mid = list(map(median, runs))
            ax.errorbar(CURVE_SIZES, mid, yerr=[[v-min(s) for s, v in zip(runs, mid)],
                                                 [max(s)-v for s, v in zip(runs, mid)]],
                        color=color, fmt=shape+"-", lw=2.1, ms=6, capsize=4, label=label)
        ax.set_xticks(CURVE_SIZES, [f"{n:,}" for n in CURVE_SIZES])
        ax.set_xlabel("Training rows", color=INK, labelpad=6)
        ax.set_ylabel("Seconds", color=INK, labelpad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID)
        ax.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=10)
    return fig


def breakdown(original, samples):
    fig = page(3, "Time saved by kernel reuse and GPU computation",
               "The rebuild control ran once. Reuse bars show 12-run medians and ranges. Scheduling also differs in the control.")
    for name, ax in zip(PRIMARY, panels(fig, left=.157, gap=.165, bottom=.29)):
        control, = [float(r["total"]) for r in original if r["dataset"] == name and r["method"] == "cpu-repeat"]
        groups = [[control], samples(name, "cpu"), samples(name, "13-overlap")]
        values = list(map(median, groups))
        for i, (v, group, color) in enumerate(zip(values, groups, (OTHER, CPU, GPU))):
            ax.barh(i, v, color=color, height=.5)
            if i:
                ax.errorbar(v, i, xerr=[[v-min(group)], [max(group)-v]], color=INK, capsize=4, lw=1.3)
            ax.text(max(group) + control*.035, i, f"{v:.2f} s", va="center", size=10.5, color=INK, weight="bold")
        ax.set_yticks(range(3), ["CPU rebuild", "CPU reuse", "CUDA reuse"], color=INK)
        ax.set_xlim(0, control * 1.32)
        ax.set_ylim(2.5, -.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel(f"Saved {values[0]-values[1]:.2f} s with reuse, then {values[1]-values[2]:.2f} s with CUDA",
                      size=10, color=INK, labelpad=10)
    return fig


def heatmap(scores):
    fig = page(4, "Cross-validation accuracy across the search grid",
               "Five fixed folds. Each cell counts all validation rows once. The outlined cell is the selected candidate.")
    axes = panels(fig, left=.092, top=.676, bottom=.263)
    color = mpl.colors.LinearSegmentedColormap.from_list("accuracy", ["#ecf6f7", "#90cfc2", "#00564e"])
    for name, n, ax in zip(PRIMARY, (4000, 6000), axes):
        candidates = scores[name, "reference", 1]
        values = {(float(r["C"]), float(r["gamma"])): 100*int(r["correct"])/n for r in candidates}
        winner = min(values, key=lambda key: (-values[key], *key))
        for i, c in enumerate((8, 2, .5)):
            for j, g in enumerate((-15, -13, -11)):
                key = c, 2.**g
                pct = values[key]
                fill = color((pct-86)/12)
                ax.add_patch(Rectangle((j+.012, i+.016), .976, .968, color=fill, lw=0))
                ax.text(j+.5, i+.5, f"{math.floor(pct*100+.5)/100:.2f}%", color="white" if fill[1]<.59 else INK,
                        va="center", ha="center", weight="bold", size=12)
                if key == winner:
                    ax.add_patch(Rectangle((j+.045, i+.06), .91, .88, fill=False, lw=2.7, edgecolor="#ffbd56"))
        ax.set(xlim=(0, 3), ylim=(3, 0))
        ax.set_xticks([.5, 1.5, 2.5], ["2⁻¹⁵", "2⁻¹³", "2⁻¹¹"])
        ax.set_yticks([.5, 1.5, 2.5], ["8", "2", "0.5"])
        ax.set_xlabel("Gamma (γ)", color=INK, labelpad=6)
        ax.set_ylabel("Cost (C)", color=INK, labelpad=6)
    return fig


def memory(samples):
    fig = page(5, "Peak memory during paired training jobs",
               "12 processes per build and workload. Bars show the highest observed peak. Sampling every 25 ms can miss brief peaks.")
    axes = panels(fig, bottom=.242)
    for name, ax in zip(PRIMARY, axes):
        for i, variant in enumerate(("cpu", "12-overlap", "13-overlap")):
            for offset, label, metric, color in ((-.18, "Host RAM", "ram_kib", CPU), (.18, "GPU memory", "gpu_kib", GPU)):
                values = [x/1024 for x in samples(name, variant, metric)]
                x, peak = i+offset, max(values)
                ax.bar(x, peak, color=color, width=.33, label=label if i == 0 else None)
                ax.text(x, peak+54, f"{peak:,.0f}", ha="center", color=INK, size=9.6, weight="bold")
                ax.vlines(x, min(values), peak, colors=INK, lw=2)
        ax.set_xticks(range(3), ["CPU", "CUDA 12.9", "CUDA 13.5.1"])
        ax.set_ylim(0, 2130)
        ax.set_yticks(range(0, 2001, 500))
        ax.set_ylabel("MiB", color=INK)
        ax.grid(axis="y", color=GRID)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1, 1.335), ncol=2, frameon=False, labelcolor=INK, fontsize=10)
    return fig


def wilson(p, n):
    z = 1.96
    center = p + z*z/(2*n)
    radius = z * math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(center+s*radius)/(1+z*z/n) for s in (-1, 1)]


def accuracy(runs):
    fig = page(6, "Held-out accuracy across five implementations",
               "The same 1,000 unseen rows were used for each model. Lines show 95% Wilson intervals for the proportion correct.")
    methods = ["reference", "cpu", "cuda", "thunder", "cuml"]
    axes = panels(fig, left=.185, bottom=.257, gap=.075)
    for name, ax in zip(PRIMARY, axes):
        for i, method in enumerate(methods):
            group = [r for r in runs if r["dataset"] == name and r["method"] == method]
            successes, = {int(r["held_correct"]) for r in group}
            pct = successes / 1000
            low, high = wilson(pct, 1000)
            color = GPU if method == "cuda" else CPU if method == "cpu" else DIM
            ax.hlines(i, low, high, color=color, lw=2.2)
            ax.plot(pct, i, "o", ms=8, color=color, mec="white")
            ax.text(.999, i, f"{pct:.1%}", va="center", ha="right", color=color, weight="bold", size=10.4)
        ax.set_xlim(.959, 1)
        ax.set_ylim(4.5, -.5)
        ax.set_yticks(range(5), ["LIBSVM", "Optimized CPU", "CUDA-LIBSVM", "ThunderSVM", "cuML"])
        ax.set_xticks([.96, .97, .98, .99, 1])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0%}"))
        ax.set_xlabel("Correct predictions", color=INK, labelpad=7)
        ax.grid(axis="x", color=GRID)
    axes[1].tick_params(labelleft=False)
    return fig


def render(output):
    runs, scores = validate(BASE)
    rows = read(RELEASE / "timings.csv")
    expected = [(n, i, v, state) for n, i, v in schedule(True) for state in PASSES]
    if [(r["dataset"], int(r["trial"]), r["variant"], r["pass"]) for r in rows] != expected:
        raise ValueError("unexpected release schedule")

    def samples(name, variant, metric="total"):
        values = [float(r[metric]) for r in rows if r["dataset"] == name
                  and r["variant"] == variant and r["pass"] == "cold"]
        if any(not (0 <= x < math.inf) or (x == 0) != (metric == "gpu_kib" and variant == "cpu") for x in values):
            raise ValueError(f"invalid {metric} sample")
        return values

    output.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cuda-libsvm",
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    figures = {"workflow": workflow, "runtime": runtime, "reuse": lambda: breakdown(runs, samples),
               "grid": lambda: heatmap(scores), "memory": lambda: memory(samples),
               "accuracy": lambda: accuracy(runs)}
    for name, draw in figures.items():
        fig = draw()
        svg = output / f"{name}.svg"
        fig.savefig(svg, metadata={"Date": None, "Creator": None, "Title": fig.get_label()})
        # Matplotlib leaves spaces at the ends of SVG path lines.
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text("".join(line.rstrip()+"\n" for line in lines), encoding="utf-8", newline="\n")
        fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
        fig.savefig(output / f"{name}.png", dpi=180, metadata={"Software": None})
        plt.close(fig)
