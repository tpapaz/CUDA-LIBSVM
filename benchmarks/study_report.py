"""Recheck the recorded trials and render the release comparison offline."""
import csv
from collections import defaultdict
from statistics import median

from study import GPU, METHODS, PRIMARY, schedule
from study_collect import write


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["dataset"], row["method"], int(row["trial"])


def correct(rows, column):
    return sum(row[column] == row["label"] for row in rows)


def validate(timings, folder):
    runs = read(timings)
    if list(map(key, runs)) != [*schedule(True), *schedule(False)]:
        raise ValueError("incomplete or reordered study")
    grid = [(c, 2.**g) for g in (-15, -13, -11) for c in (.5, 2, 8)]
    scores = defaultdict(list)
    for row in read(folder / "scores.csv"):
        scores[key(row)].append(row)
    if set(scores) != set(map(key, runs)):
        raise ValueError("candidate runs differ from timings")
    for name in ("small", *PRIMARY):
        cv = read(folder / f"{name}-cv.csv")
        held = read(folder / f"{name}-held.csv")
        expected = {"prepared": 4000, "automatic": 6000, "small": 100}[name]
        if (len(cv) != expected or len(held) != (20 if name == "small" else 1000)
                or set(int(r["fold"]) for r in cv) != set(range(5))
                or len({r["row"] for r in cv}) != expected):
            raise ValueError(f"{name} split mismatch")
        for r in runs:
            if r["dataset"] != name:
                continue
            candidates = scores[key(r)]
            best = min(candidates, key=lambda a: (-int(a["correct"]), float(a["C"]), float(a["gamma"])))
            if r["method"] == "cuda":
                r["export_errors"] = sum(row[r["api"]] != row[r["held"]] for row in held)
            if ([(float(a["C"]), float(a["gamma"])) for a in candidates] != grid
                    or any(correct(cv, a["cv"]) != int(a["correct"]) for a in candidates)
                    or (r["C"], r["gamma"], r["cv_correct"]) != (best["C"], best["gamma"], best["correct"])
                    or correct(held, r["held"]) != int(r["held_correct"])
                    or (r["method"] == "cuda") != bool(r["api"])
                    or int(r["n"]) != expected or int(r["fits"]) != 45
                    or int(r["ram_kib"]) <= 0 or float(r["total"]) <= 0
                    or (int(r["gpu_kib"]) > 0) != (r["method"] in GPU)):
                raise ValueError(f"invalid trial {key(r)}")
    preset = read(folder / "original-grid.csv")
    folds = read(folder / "original-folds.csv")
    winner = min(preset, key=lambda a: (-int(a["correct"]), float(a["C"]), float(a["gamma"])))
    if (winner["selected"] != "1" or len(folds) != 100 or set(int(r["fold"]) for r in folds) != set(range(5))
            or len(preset) != 110 or sum(int(a["selected"]) for a in preset) != 1
            or {(float(a["C"]), float(a["gamma"])) for a in preset} !=
            {(2.**c, 2.**g) for c in range(-5, 16, 2) for g in range(3, -16, -2)}):
        raise ValueError("original grid mismatch")
    return runs, scores


def report(timings, evidence, folder):
    runs, scores = validate(timings, evidence)
    folder.mkdir(parents=True, exist_ok=True)
    summary, pairs, gates = [], [], []
    for name in ("small", *PRIMARY):
        groups = {m: [r for r in runs if r["dataset"] == name and r["method"] == m] for m in METHODS}
        reference = scores[name, "reference", 1]
        for method, group in groups.items():
            times = [float(r["total"]) for r in group]
            medians = [median(float(r[k]) for r in group) for k in ("search", "fit", "total")]
            peaks = [max(int(r[k]) for r in group) / 1024 for k in ("ram_kib", "gpu_kib")]
            accuracy = [int(r["held_correct"]) for r in group]
            delta = max(abs(int(a["correct"]) - int(b["correct"]))
                        for r in group for a, b in zip(scores[key(r)], reference))
            summary.append([name, method, len(group), *medians, min(times), max(times), *peaks,
                            min(accuracy), max(accuracy), delta])
        if name == "small":
            continue
        ratios = []
        for cpu, cuda in zip(groups["cpu"], groups["cuda"], strict=True):
            i = int(cpu["trial"])
            ratio = float(cpu["total"]) / float(cuda["total"])
            ratios.append(ratio)
            pairs.append([name, i, "cpu" if i % 2 else "cuda", cpu["total"], cuda["total"], ratio])
        wins = sum(r > 1 for r in ratios)
        ordered = sorted(ratios)
        quality = all(int(g["held_correct"]) >= int(c["held_correct"]) - 1
                      and g["export_errors"] == 0 for c, g in zip(groups["cpu"], groups["cuda"]))
        target = median(ratios) >= 1.20 and wins >= 11 and quality
        gates.append([name, wins, median(ratios), ordered[1], ordered[-2], min(ratios), max(ratios),
                      quality, "pass" if target else "hold"])
    write(folder / "summary.csv", ("dataset method trials median_search median_fit median_total min_total "
          "max_total max_ram_mib max_gpu_mib held_min held_max max_cv_delta_vs_reference").split(), summary)
    write(folder / "pairs.csv", "dataset trial first cpu cuda ratio".split(), pairs)
    write(folder / "release.csv", "dataset wins median second second_last min max quality result".split(), gates)
    plot(folder, pairs, gates)


def plot(folder, pairs, gates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    ink, muted = "#172F46", "#465F72"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), sharey=True)
    fig.subplots_adjust(left=.085, right=.97, top=.71, bottom=.23, wspace=.10)
    fig.text(.035, .906, "Does CUDA shorten the time to a saved model?", size=20, color=ink, weight="bold")
    fig.text(.036, .844, "Gisette    /    5,000 features    /    8 CPU threads    /    One fresh process per measurement",
             size=11, color=muted)
    for ax, gate, title, color in zip(axes, gates, ("4,000 prepared", "6,000 with fold scaling"),
                                      ("#315C87", "#007669")):
        name, wins, ratio = gate[:3]
        values = [p[-1] for p in pairs if p[0] == name]
        ax.set_title(f"{title}     ·     {ratio:.2f}× median", loc="left", size=13, weight="bold", color=ink, pad=13)
        ax.set_xlim(.4, 12.6)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel(f"Trial pair     /     {wins} of 12 CUDA wins", color=ink, labelpad=10)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}×"))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.grid(axis="y", color="#E5ECF1")
        ax.set_axisbelow(True)
        ax.axhline(1., color=ink, lw=1.2)
        ax.axhline(1.2, color="#AA5515", ls="--", lw=1.5)
        ax.axhline(ratio, color=color, lw=1.2, alpha=.55)
        ax.scatter(range(1, 13), values, color=color, s=46, edgecolor="white", zorder=3)
    values = [p[-1] for p in pairs]
    axes[0].set_ylim(min(.8, min(values)-.08), max(1.35, max(values)+.08))
    fig.text(.036, .085, "Each dot shows CPU time divided by CUDA time. Above 1× CUDA is faster.", color=ink, size=11)
    fig.text(.036, .034, "Both workloads must reach a median of 1.20× (dashed line) and at least 11 CUDA wins.", color=muted, size=10)
    fig.savefig(folder / "paired.png", dpi=160, metadata={"Software": None})
    plt.close(fig)
