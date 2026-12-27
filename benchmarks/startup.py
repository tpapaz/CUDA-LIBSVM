"""Measure CUDA startup and repeated training on the frozen Phase 5 splits."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median

from exports import checksum, upstream_predictions
from study import BASE, FIVE_WAY, HERE, PRIMARY, RESULTS, observe
from study_collect import TOOLS, check_api, write
from study_report import read

BUILDS = {"11": Path("legacy"), "12": TOOLS, "13": Path("cuda13")}
PASSES = ("cold", "warm")
COLUMNS = ("dataset trial variant pass load first_call init upload distance rbf download pack "
           "solver search final_kernel fit save total ram_kib gpu_kib").split()


def paired(name, first, gpu):
    # Share the CPU observation within a trial and balance the GPU order.
    for i in range(12):
        offset = (i // 2) % len(gpu)
        order = ["cpu", *gpu[offset:], *gpu[:offset]]
        for variant in (order if i % 2 == 0 else reversed(order)):
            yield name, first + i, variant


def schedule(release=False):
    if release:
        for name in PRIMARY:
            yield from paired(name, 1, ["12-overlap", "13-overlap"])
        return
    controls = ["11-lazy", "11-eager", "12-lazy", "12-eager", "11-overlap"]
    for i in range(3):
        for variant in controls[i:] + controls[:i]:
            yield "prepared", i + 1, variant
    # Separate replication of the two modern configurations on the close case.
    for name, first in (("prepared", 1), ("automatic", 1), ("prepared", 13)):
        gpu = ["12", "12-overlap"]
        if name == "prepared" and first == 1:
            gpu.append("11")
        yield from paired(name, first, gpu)


def reference(name):
    def selected(path):
        return [r for r in read(path) if r["dataset"] == name
                and r["method"] == "cpu" and r["trial"] == "1"]
    # The current exporter preserves more digits. The scores are unchanged.
    ref, = selected(FIVE_WAY)
    grid = selected(BASE / "scores.csv")
    cv = read(BASE / f"{name}-cv.csv")
    expected = [[r["C"], r["gamma"], r["correct"]] for r in grid]
    labels = [r[c["cv"]] for c in grid for r in cv]
    return ref, expected, labels


def verify(run, name, trial, variant, baseline):
    ref, grid, labels = baseline
    memory = json.loads((run / "memory.json").read_text())
    if memory["exit"] or not memory["ram_kib"] or bool(memory["gpu_kib"]) != (variant != "cpu"):
        raise ValueError(f"{run}: failed worker or unexpected GPU use")
    with (run / "log").open() as stream:
        rows = list(csv.reader(stream))
    if rows.pop() != ["threads", "8", "8"]:
        raise ValueError(f"{run}: unexpected thread budget")
    for state in PASSES:
        overlap = ""
        if variant.endswith("-overlap"):
            tag, overlap = rows.pop(0)
            if tag != "overlap" or float(overlap) <= 0:
                raise ValueError(f"{run}: missing startup measurement")
        candidates, rows = rows[:9], rows[9:]
        best, counts, timing, extra, fit, predictions = rows[:6]
        rows = rows[6:]
        mode = "cpu" if variant == "cpu" else "cuda"
        model = run / "export" / state
        ranges = model / "classifier.range"
        if (candidates != [["candidate", *r] for r in grid]
                or best != ["best", ref["C"], ref["gamma"], ref["cv_correct"]]
                or counts != ["counts", ref["distances"], ref["kernels"], ref["fits"]]
                or timing[:4] != ["timing", mode, ref["n"], ref["d"]]
                or extra[:3] != ["final_kernel", ref["extra_distances"], ref["extra_kernels"]]
                or fit[:2] != ["refit", ref["n"]]
                or predictions != ["predictions", ref["team"], *labels]
                or checksum(model / "classifier.model") != ref["model_sha256"]
                or (checksum(ranges) if ranges.exists() else "") != ref["range_sha256"]):
            raise ValueError(f"{run}/{state}: result differs from Phase 5")
        yield [name, trial, variant, state, timing[4], overlap, *timing[5:], extra[3], *fit[2:],
               memory["ram_kib"], memory["gpu_kib"]]
    if rows:
        raise ValueError(f"{run}: unexpected extra rows")


def measure(args):
    import pynvml as nv
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(args.device)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS="8",
                      OPENBLAS_NUM_THREADS="8", OMP_WAIT_POLICY="PASSIVE", OMP_DYNAMIC="FALSE")
    for row in read(BASE / "inputs.csv"):
        if row["file"].split(".")[0] in PRIMARY and checksum(Path(row["file"])) != row["sha256"]:
            raise ValueError(f"input mismatch: {row['file']}")
    refs = {name: reference(name) for name in PRIMARY}
    timings = []
    for name, trial, variant in schedule(args.release):
        run = args.results / f"{name}-{trial}-{variant}"
        if not (run / "verified").exists():
            run.mkdir(parents=True)
            print(run, flush=True)
            binary = TOOLS if variant == "cpu" else BUILDS[variant[:2]]
            command = [binary / "pilot", "cpu" if variant == "cpu" else "cuda", name,
                       "--parallel", "--verify", "--twice", "--export", run / "export"]
            if name == "automatic":
                command.append("--minmax")
            setting = variant.partition("-")[2]
            os.environ.pop("CUDA_MODULE_LOADING", None)
            if setting == "overlap":
                command.append("--overlap-init")
            elif setting:
                os.environ["CUDA_MODULE_LOADING"] = setting.upper()
            observe(command, args.prefix, run, device)
        timings.extend(verify(run, name, trial, variant, refs[name]))
        (run / "verified").touch()
    for name in PRIMARY:
        ref = refs[name][0]
        variant = "12-overlap" if args.release else "12"
        dest = args.results / f"{name}-1-{variant}" / "export" / "cold"
        exported = upstream_predictions(TOOLS, dest, name, args.prefix)
        baseline = [r[ref["held"]] for r in read(BASE / f"{name}-held.csv")]
        for version in (("12", "13") if args.release else ("12",)):
            api = check_api(name, [ref["C"], ref["gamma"]], (ref["model_sha256"], ref["range_sha256"]),
                            args.prefix, BUILDS[version])
            if not (api == exported == baseline):
                raise ValueError(f"{name} CUDA {version}: held-out predictions differ")
            print(name, "CUDA", version, "verified", len(api), "predictions")
    write(args.results / "timings.csv", COLUMNS, timings)


def report(folder, release=False):
    rows = read(folder / "timings.csv")
    expected = [(n, i, v, state) for n, i, v in schedule(release) for state in PASSES]
    if [(r["dataset"], int(r["trial"]), r["variant"], r["pass"]) for r in rows] != expected:
        raise ValueError("incomplete or reordered trials")
    groups = {}
    for row in rows:
        block = row["dataset"] if int(row["trial"]) <= 12 else "replication"
        key = block, row["variant"]
        total = float(row["total"])
        if (not math.isfinite(total) or total <= 0 or int(row["ram_kib"]) <= 0
                or (int(row["gpu_kib"]) > 0) != (row["variant"] != "cpu")):
            raise ValueError(f"invalid measurement: {key}")
        groups.setdefault(key, {p: [] for p in PASSES})[row["pass"]].append(total)
    print("workload variant first_s repeat_s   CPU/GPU (first, repeat, both)   first wins, inner interval, range")
    for (name, variant), times in sorted(groups.items()):
        first, repeat = times["cold"], times["warm"]
        print(name, variant, f"{median(first):.4f}", f"{median(repeat):.4f}", end=" ")
        if variant == "cpu" or len(first) < 12:
            print()
            continue
        cpu = groups[name, "cpu"]
        ratios = [(a/b, c/d, (a+c)/(b+d))
                  for a, b, c, d in zip(cpu["cold"], first, cpu["warm"], repeat, strict=True)]
        values = sorted(r[0] for r in ratios)
        wins = sum(r > 1 for r in values)
        print(*(f"{median(col):.4f}" for col in zip(*ratios)), f"{wins}/12",
              f"{values[1]:.4f}..{values[-2]:.4f}", f"{values[0]:.4f}..{values[-1]:.4f}",
              "pass" if wins >= 11 and median(values) >= 1.20 else "hold")
        if release:
            print("  First job, trials 1-12", *(f"{r[0]:.4f}" for r in ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("measure", "report"))
    parser.add_argument("--release", action="store_true", help="compare integrated CUDA 12 and 13 builds")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--prefix", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    study = "release" if args.release else "startup"
    if args.mode == "measure":
        args.results = args.results or Path(study + "-runs")
        measure(args)
    else:
        default_dir = RESULTS / "release" if args.release else HERE / "archive" / "startup"
        report(args.results or default_dir, args.release)
