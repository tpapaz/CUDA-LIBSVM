"""Rebuild the v2 gallery from checked-in observations. No GPU is required."""
import math
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter

from prepare import CURVE_SIZES
from startup import PASSES, schedule
from study import BASE, FIVE_WAY, PRIMARY, RESULTS
from study_report import read, scaling_times, validate

INK, DIM, GRID = "#20252a", "#4d565d", "#dfe3e6"
CPU, GPU, OTHER = "#41474c", "#00746a", "#90999e"
LABELS = ("4,000 prepared rows", "6,000 scaled rows")
METHODS = {"cuda": "CUDA-LIBSVM v2", "cpu": "Optimized CPU", "cuml": "NVIDIA cuML",
           "thunder": "ThunderSVM", "reference": "LIBSVM 3.37"}
RELEASE = RESULTS / "release"


def page(title, note, height=4.5):
    fig = plt.figure(figsize=(10, height), facecolor="white")
    fig.set_label(title)
    fig.text(.04, .895, title, color=INK, size=16, weight="bold")
    fig.text(.04, .82, note, color=DIM, size=10.4)
    return fig


def panels(fig, titles=LABELS, left=.10, right=.955, top=.635, bottom=.17, gap=.11):
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=2 * gap / (right - left - gap))
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", size=11.5, weight="bold", color=INK, pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=DIM, labelsize=9.8)
        ax.set_axisbelow(True)
    return axes


def workflow():
    fig = page("From training rows to a LIBSVM model",
               "The GPU computes similarities. The CPU compares settings and fits the final model.", height=4.65)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    def box(x, y, kind, title, lines, color, background):
        ax.add_patch(Rectangle((x, y), .205, .252, facecolor=background))
        ax.plot([x, x+.205], [y+.252]*2, color=color, lw=2.2)
        ax.text(x+.014, y+.197, kind, color=color, size=9.4, weight="bold")
        ax.text(x+.014, y+.144, title, color=INK, size=12, weight="bold")
        ax.text(x+.014, y+.103, lines, color=INK, size=10, va="top", linespacing=1.36)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.45, color=DIM))

    host = CPU, "#f1f3f4"
    device = GPU, "#e7f4f1"
    box(.04, .49, "CPU", "Read the data", "Assign folds and fit\noptional scale ranges.", *host)
    box(.04, .166, "GPU", "Start CUDA", "Initialize the device\nwhile reading data.", *device)
    box(.278, .166, "GPU", "Find distances", "Reuse each table while\ninputs stay fixed.", *device)
    box(.516, .166, "GPU", "Vary gamma", "Build kernel rows and\nsend them in blocks.", *device)
    box(.516, .49, "CPU", "Compare costs", "Reuse the kernel for\neach value of C.", *host)
    box(.754, .49, "CPU", "Refit the winner", "Fit on all training rows\nwith the best C and γ.", *host)
    box(.754, .166, "CPU", "Save the model", "Write scores, folds and\nan optional range file.", *host)
    ax.plot([.245, .38], [.616, .616], color=DIM, lw=1.45)
    ax.text(.316, .647, "Upload", ha="center", size=10.4, weight="bold", color=DIM)
    arrow((.38, .62), (.38, .422))
    arrow((.245, .292), (.278, .292))
    arrow((.483, .292), (.516, .292))
    arrow((.619, .418), (.619, .49))
    arrow((.721, .616), (.754, .616))
    arrow((.856, .49), (.856, .42))
    fig.text(.04, .065, "Prepared features need one distance table. Automatic scaling needs one per fold and one for the final fit.",
             color=DIM, size=10)
    return fig


def runtime(times, baseline):
    direct = baseline == "reference"
    title = "Direct LIBSVM and CUDA-LIBSVM v2" if direct else "What CUDA adds when both versions reuse distances"
    note = ("Each step up the time axis means ten times as long." if direct
            else "The CUDA times include startup and data transfers.")
    fig = page(title, f"Time from input to saved model on Gisette. {note}", height=4.75)
    axes = panels(fig, ("Prepared features", "Automatic scaling"), left=.09, right=.83,
                  gap=.195, bottom=.22)
    for name, ax in zip(PRIMARY, axes):
        medians = {}
        for method, color, shape in ((baseline, CPU, "o"), ("cuda", GPU, "s")):
            runs = [times[name, n, method] for n in CURVE_SIZES]
            mid = medians[method] = list(map(median, runs))
            ax.errorbar(CURVE_SIZES, mid, yerr=[[v-min(s) for s, v in zip(runs, mid)],
                                                 [max(s)-v for s, v in zip(runs, mid)]],
                        color=color, fmt=shape+"-", lw=2, ms=6 if method == baseline else 5,
                        mfc="white" if method == baseline else color, mew=1.3, elinewidth=1, capsize=3)
            for label, offset, weight in ((METHODS[method], 4, "bold"), (f"{mid[-1]:.2f} s", -9, "normal")):
                ax.annotate(label, (CURVE_SIZES[-1], mid[-1]), xytext=(9, offset), textcoords="offset points",
                            va="center", color=color, weight=weight, size=9.6)
        ax.set_xticks([500, 2000, 4000, 6000], ["500", "2,000", "4,000", "6,000"])
        ax.set_xlim(250, 6150)
        ax.set_xlabel("Training rows", color=INK, labelpad=6)
        if direct:
            ax.set_yscale("log")
            ax.set_yticks([.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_ylim(.09, 1200)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 3, 5, 10]))
            ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.06)
            for n, cpu, cuda in zip(CURVE_SIZES, medians["cpu"], medians["cuda"]):
                if cuda < cpu:
                    ax.annotate(f"First CUDA lead\nat {n:,} rows", (n, cuda), xytext=(.04, .76),
                                textcoords="axes fraction", va="center", color=DIM, size=9.6,
                                arrowprops=dict(arrowstyle="-", color=DIM, lw=.8, shrinkB=8))
                    break
        ax.grid(axis="y", color=GRID, lw=.8)
    axes[0].set_ylabel("Seconds (log scale)" if direct else "Seconds", color=INK, labelpad=5)
    fig.text(.04, .048, "Points show three-run medians. Whiskers span the full range. Eight CPU cores and one RTX A6000 were available.",
             color=DIM, size=9.4)
    return fig


def comparison(runs):
    fig = page("Time to tune and save a model on Gisette",
               "Nine settings, five folds. The dots show median times. Direct LIBSVM ran once per workload.")
    axes = panels(fig, left=.216, right=.875, gap=.13)
    for name, ax in zip(PRIMARY, axes):
        labels = []
        for i, method in enumerate(METHODS):
            group = [float(r["total"]) for r in runs if r["dataset"] == name and r["method"] == method]
            labels.append(f"{METHODS[method]}  ({len(group)})")
            value = median(group)
            color = GPU if method == "cuda" else CPU
            ax.hlines(i, min(group), max(group), color=color, lw=2)
            ax.plot(value, i, "s" if method == "cuda" else "o", ms=6.5, color=color,
                    mfc=color if method == "cuda" else "white", mew=1.4)
            ax.text(1.31, i, f"{value:.3f} s", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    weight="bold" if method == "cuda" else "normal", color=color, size=10)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels)-.5, -.5)
        ax.set_xscale("log")
        ax.set_xlim(.8, 1100)
        ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="x", color=GRID, lw=.75)
        ax.grid(axis="y", color=GRID, lw=.55)
        ax.set_xlabel("Seconds (log scale)", color=INK, labelpad=6)
    fig.text(.04, .672, "Method (runs)", color=INK, weight="bold", size=10)
    axes[1].tick_params(labelleft=False)
    return fig


def paired_plot(folder, pairs, gates):
    fig = page("CUDA speedup over the optimized CPU",
               "Each dot compares two fresh runs. Above 1×, CUDA finished first. The dashed line marks the 1.20× target.")
    ratios = [p[-1] for p in pairs]
    limits = min(.8, min(ratios)-.08), max(1.35, max(ratios)+.08)
    for ax, gate in zip(panels(fig, left=.09, right=.935, gap=.12), gates):
        name, wins, ratio = gate[:3]
        values = [p[-1] for p in pairs if p[0] == name]
        ax.set_xlim(.4, 12.6)
        ax.set_ylim(*limits)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel(f"Trial pair   ({wins} of 12 CUDA wins)", color=INK, labelpad=8)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}×"))
        ax.grid(axis="y", color=GRID)
        ax.axhline(1., color=CPU, lw=1.2)
        ax.axhline(1.2, color=CPU, ls="--", lw=1.1)
        ax.axhline(ratio, color=GPU, lw=1.1)
        ax.set_title(f"{ratio:.2f}× median", loc="right", size=10, color=GPU, weight="bold", pad=12)
        ax.scatter(range(1, 13), values, color=GPU, s=42, edgecolor="white", zorder=3)
    fig.savefig(folder / "paired.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def breakdown(runs):
    fig = page("Recomputing or reusing distances and kernels",
               "CPU rebuild ran once with a different schedule. The other bars show medians and ranges from 12 runs.")
    for name, ax in zip(PRIMARY, panels(fig, left=.16, gap=.165, bottom=.19)):
        groups = [[float(r["total"]) for r in runs if r["dataset"] == name and r["method"] == method]
                  for method in ("cpu-repeat", "cpu", "cuda")]
        control, = groups[0]
        values = list(map(median, groups))
        for i, (v, group, color) in enumerate(zip(values, groups, (OTHER, CPU, GPU))):
            ax.barh(i, v, color=color, height=.5)
            if i:
                ax.errorbar(v, i, xerr=[[v-min(group)], [max(group)-v]], color=INK, capsize=4, lw=1.3)
            ax.text(max(group) + control*.035, i, f"{v:.2f} s", va="center", size=10.5, color=INK, weight="bold")
        ax.set_yticks(range(3), ["CPU rebuild", "CPU reuse", "CUDA reuse"], color=INK)
        ax.set_xlim(0, control * 1.35)
        ax.set_ylim(2.5, -.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel("Seconds to a saved model", color=INK, labelpad=7)
    return fig


def heatmap(scores):
    fig = page("Validation accuracy for nine settings",
               "Every row takes one turn in validation. The outline marks the highest score across all five folds.")
    axes = panels(fig, left=.092)
    color = mpl.colors.LinearSegmentedColormap.from_list("accuracy", ["#e7f4f1", "#8dc7be", "#003931"])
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
                    ax.add_patch(Rectangle((j+.045, i+.06), .91, .88, fill=False, lw=2, edgecolor="white"))
        ax.set(xlim=(0, 3), ylim=(3, 0))
        ax.set_xticks([.5, 1.5, 2.5], ["2⁻¹⁵", "2⁻¹³", "2⁻¹¹"])
        ax.set_yticks([.5, 1.5, 2.5], ["8", "2", "0.5"])
        ax.set_xlabel("Gamma (γ)", color=INK, labelpad=6)
        ax.set_ylabel("Cost (C)", color=INK, labelpad=6)
    return fig


def memory(samples):
    fig = page("Peak memory during paired training jobs",
               "Bars show the highest peak across 12 processes. Sampling every 25 ms can miss brief peaks.")
    axes = panels(fig, bottom=.14)
    for name, ax in zip(PRIMARY, axes):
        for i, variant in enumerate(("cpu", "12-overlap", "13-overlap")):
            for offset, label, metric, color in ((-.18, "Host RAM", "ram_kib", CPU), (.18, "GPU memory", "gpu_kib", GPU)):
                values = [x/1024 for x in samples(name, variant, metric)]
                x, peak = i+offset, max(values)
                ax.bar(x, peak, color=color, width=.33, label=label if i == 0 else None)
                ax.text(x, peak+54, f"{peak:,.0f}", ha="center", color=INK, size=9.6, weight="bold")
                ax.vlines(x, min(values), peak, colors="white", lw=1.5)
        ax.set_xticks(range(3), ["CPU", "CUDA 12.9", "CUDA 13.5.1"])
        ax.set_ylim(0, 2130)
        ax.set_yticks(range(0, 2001, 500))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_ylabel("MiB", color=INK)
        ax.grid(axis="y", color=GRID)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.97, .963),
               ncol=2, frameon=False, labelcolor=INK, fontsize=10)
    return fig


def wilson(p, n):
    z = 1.96
    center = p + z*z/(2*n)
    radius = z * math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(center+s*radius)/(1+z*z/n) for s in (-1, 1)]


def accuracy(runs):
    fig = page("Accuracy on 1,000 unseen digits",
               "Each model predicts the same test set. Lines show 95% Wilson intervals for the proportion correct.")
    axes = panels(fig, left=.19, gap=.075)
    for name, ax in zip(PRIMARY, axes):
        for i, method in enumerate(METHODS):
            group = [r for r in runs if r["dataset"] == name and r["method"] == method]
            successes, = {int(r["held_correct"]) for r in group}
            pct = successes / 1000
            low, high = wilson(pct, 1000)
            color = GPU if method == "cuda" else CPU
            ax.hlines(i, low, high, color=color, lw=2.2)
            ax.plot(pct, i, "s" if method == "cuda" else "o", ms=8, color=color, mec="white")
            ax.text(.999, i, f"{pct:.1%}", va="center", ha="right", color=color, weight="bold", size=10.4)
        ax.set_xlim(.959, 1)
        ax.set_ylim(len(METHODS)-.5, -.5)
        ax.set_yticks(range(len(METHODS)), list(METHODS.values()))
        ax.set_xticks([.96, .97, .98, .99, 1])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0%}"))
        ax.set_xlabel("Correct predictions", color=INK, labelpad=7)
        ax.grid(axis="x", color=GRID)
    axes[1].tick_params(labelleft=False)
    return fig


def render(output):
    runs, scores = validate(FIVE_WAY, BASE)
    times = scaling_times(RESULTS / "scaling")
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
                         "pdf.fonttype": 42, "font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"]})
    figures = {"workflow": workflow, "overall": lambda: runtime(times, "reference"),
               "runtime": lambda: runtime(times, "cpu"), "comparison": lambda: comparison(runs),
               "reuse": lambda: breakdown(runs), "grid": lambda: heatmap(scores),
               "memory": lambda: memory(samples), "accuracy": lambda: accuracy(runs)}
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
