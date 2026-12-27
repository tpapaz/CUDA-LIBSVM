"""Validate the recorded trials and rebuild comparison tables offline."""
import csv
import math
from collections import defaultdict
from statistics import median

from measure_crossover import THREADS, schedule as scaling_schedule
from study import GPU, METHODS, PRIMARY, schedule
from study_collect import write

CANDIDATES = [(c, 2.**g) for g in (-15, -13, -11) for c in (.5, 2, 8)]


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
            if ([(float(a["C"]), float(a["gamma"])) for a in candidates] != CANDIDATES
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


def scaling_times(folder):
    """Keep the three methods paired by round and verify the evidence behind each point."""
    times, exports, validation = defaultdict(list), {}, {}
    for row, expected in zip(read(folder / "timings.csv"), scaling_schedule(True), strict=True):
        _, n, mode, method = expected
        seconds = float(row["input_to_model"])
        model = row["model_sha256"]
        checks = row["range_sha256"], row["cv_sha256"]
        if ((int(row["round"]), int(row["n"]), row["dataset"], row["backend"]) != expected
                or int(row["threads"]) != THREADS or row["state"] != "cold" or int(row["d"]) != 5000
                or not 0 < seconds < math.inf or not model or not checks[1]
                or bool(checks[0]) != (mode == "automatic")
                or exports.setdefault((mode, n, method), model) != model
                or validation.setdefault((mode, n), checks) != checks):
            raise ValueError(f"invalid scaling trial {expected}")
        times[mode, n, method].append(seconds)
    held = read(folder / "accuracy.csv")
    scores = read(folder / "scores.csv")
    models = {(mode, n, h) for (mode, n, _), h in exports.items()}
    if (len(held) != len(models) or len(scores) != len(validation) * (len(CANDIDATES) + 1)
            or {(r["dataset"], int(r["n"]), r["model_sha256"]) for r in held} != models):
        raise ValueError("incomplete scaling evidence")
    for mode, n in validation:
        predictions = {(r["held_correct"], r["held_sha256"]) for r in held
                       if r["dataset"] == mode and int(r["n"]) == n}
        if len(predictions) != 1:
            raise ValueError(f"inconsistent test predictions for {mode}, {n} rows")
        correct, digest = predictions.pop()
        *grid, best = [r for r in scores if r["dataset"] == mode and int(r["n"]) == n]
        winner = min(grid, key=lambda r: (-int(r["correct"]), float(r["C"]), float(r["gamma"])))
        if (not digest or not 0 <= int(correct) <= 1000
                or [(float(r["C"]), float(r["gamma"])) for r in grid] != CANDIDATES
                or any(r["result"] != "candidate" or not 0 <= int(r["correct"]) <= n for r in grid)
                or best != {**winner, "result": "best"}):
            raise ValueError(f"invalid scaling scores for {mode}, {n} rows")
    return times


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
    return pairs, gates
